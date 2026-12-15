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

//
// Vulkan ray tracing path tracer renderer. Builds and dispatches the
// ray generation / closest-hit / any-hit / miss shader pipeline for
// progressive path tracing of glTF scenes. Handles accumulation,
// depth-of-field, and denoiser integration (OptiX / OIDN / DLSS).
//

#include <fmt/format.h>
#include <algorithm>
#include <string_view>
#include <chrono>
#include <thread>
#include <utility>
#include <vector>

#include <nvapp/elem_dbgprintf.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/compute_pipeline.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/sbt_generator.hpp>
#include <nvvk/specialization.hpp>
#include <nvutils/parameter_registry.hpp>
#include <nvgui/fonts.hpp>
#include <nvgui/tooltip.hpp>

#include "renderer_pathtracer.hpp"
#include "sample_schedule.hpp"

#include "scene_shader_macros.hpp"
#include "spirv_cache.hpp"
#include "cache_dir.hpp"
#include "utils.hpp"
#include "ui_helpers.hpp"
#include "ui_linear_color.hpp"

// Pre-compiled shaders
#include "_autogen/gltf_pathtrace.slang.h"

// Toggle deferred host operations for RTX pipeline creation.
// 1 = use VkDeferredOperationKHR to parallelize SPIR-V->ISA compilation across worker threads.
// 0 = create the pipeline synchronously on the calling thread (useful for comparing compile
//     times or as a workaround if the driver misbehaves with deferred ops).
// NOTE: the NVIDIA driver currently does not populate VkPipelineCreationFeedback when a
// deferred op is used, so the cache-hit flag is only meaningful with USE_DEFERRED_RTX_COMPILE=0.
#ifndef USE_DEFERRED_RTX_COMPILE
#define USE_DEFERRED_RTX_COMPILE 0
#endif

PathTracer::PathTracer()
{
  // Default parameters for overall material
  m_pushConst.maxDepth              = 15;
  m_pushConst.frameCount            = 0;
  m_pushConst.fireflyClampThreshold = 0.;  // Made every frame from m_fireflyClamp (default Auto)
  m_pushConst.numSamples            = 1;   // Number of samples per pixel

#if defined(USE_DLSS)
  m_dlss = std::make_unique<Dlss>(Dlss::Kind::RR);
#endif

#if defined(USE_OPTIX_DENOISER)
  m_optix = std::make_unique<OptiXDenoiser>();
#endif

#if defined(USE_OIDN_DENOISER)
  m_oidn = std::make_unique<OidnDenoiser>();
#endif
}

//--------------------------------------------------------------------------------------------------
// Constructor
// Initialize the device, the frame counter and the firefly clamp threshold
void PathTracer::onAttach(Resources& resources, nvvk::ProfilerGpuTimer* profiler)
{
  ::BaseRenderer::onAttach(resources, profiler);
  m_device = resources.allocator.getDevice();

  // Create pipeline cache for faster pipeline creation
  const std::filesystem::path pipelineCachePath = nvsamples::getCacheDir() / "pipeline_cache.bin";
  nvsamples::adoptLegacyCache(nvutils::getExecutablePath().parent_path() / "pipeline_cache.bin", pipelineCachePath);
  nvsamples::removeStaleTempFiles(nvsamples::getCacheDir());
  m_pipelineCache.init(m_device, pipelineCachePath);

  // Written by probeCameraMedium() before any path reads it
  NVVK_CHECK(resources.allocator.createBuffer(m_cameraMediumBuffer, sizeof(shaderio::CameraMedium),
                                              VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
  NVVK_DBG_NAME(m_cameraMediumBuffer.buffer);

  // The path tracer writes depth as a storage image. nvvk::RenderTarget only gives the G-buffer depth
  // STORAGE usage when the format supports it, which D32_SFLOAT does not on every GPU (AMD); there the
  // shader writes an R32_SFLOAT image instead, so the binding stays valid, and a copy brings it into the
  // depth buffer. That copy reinterprets 32-bit float depth only; other formats get no path-traced depth.
  {
    const VkFormat     depthFormat = resources.gBuffers.getDepthFormat();
    VkFormatProperties depthProps{};
    vkGetPhysicalDeviceFormatProperties(resources.allocator.getPhysicalDevice(), depthFormat, &depthProps);
    const bool storageDepth = (depthProps.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    const bool floatDepth   = depthFormat == VK_FORMAT_D32_SFLOAT || depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT;
    m_depthViaStaging       = !storageDepth;
    m_depthCopyable         = floatDepth;
    if(!storageDepth && !floatDepth)
      LOGW("PathTracer: depth format %d is neither a storage image nor 32-bit float; path-traced depth is not written\n",
           int(depthFormat));
    if(m_depthViaStaging)
      NVVK_CHECK(m_depthStaging.init(
          {.device = m_device, .alloc = &resources.allocator, .colorFormats = {VK_FORMAT_R32_SFLOAT}, .debugName = "PathTracer-DepthStaging"}));
  }


  // Requesting ray tracing properties
  // The SER properties are only chained (and trusted) when the extension is enabled: a driver
  // without it may still report a reordering hint, and compiling SER in would then make every
  // path-tracer pipeline fail to create.
  VkPhysicalDeviceProperties2 prop2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  prop2.pNext                  = &m_rtPipelineProperties;
  m_rtPipelineProperties.pNext = resources.settings.serHardwareAvailable ? &m_reorderProperties : nullptr;
  vkGetPhysicalDeviceProperties2(resources.allocator.getPhysicalDevice(), &prop2);

  m_supportSER = resources.settings.serHardwareAvailable
                 && (m_reorderProperties.rayTracingInvocationReorderReorderingHint & VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_EXT);

  // AMD's driver crashes creating the compute (ray-query) pipeline from this module, which also
  // holds the ray-tracing entry points; the ray-tracing pipeline works. Keep the path tracer on it.
  constexpr uint32_t kAmdVendorId = 0x1002;
  m_supportRayQuery               = prop2.properties.vendorID != kAmdVendorId;
  m_capturePipelineStats          = false;
  for(size_t i = 0; i < resources.deviceExtensions.size(); i++)
  {
    if(resources.deviceExtensions[i] == VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)
      m_capturePipelineStats = true;
  }
  if(!m_supportRayQuery)
    LOGI("PathTracer: the Ray Query technique is not supported with this driver; using the Ray Tracing Pipeline\n");
  // Keep whatever --ptUseSER asked for (the parameter is parsed before this runs); the device
  // capability only ever turns it off.
  m_useSER         = m_useSER && m_supportSER;
  m_pipelineUseSER = m_useSER;  // no pipelines exist yet; keep the first frame from invalidating
#if defined(USE_DLSS)
  m_compiled.dlssTransparency = static_cast<int>(m_dlss->getTransparencyMode());
#endif

  // If SER is not supported, force recompiling without SER
  compileShader(resources, (m_supportSER == true) ? false : true);

  // #DLSS - Fast initialization: create GBuffers if hardware available
#if defined(USE_DLSS)
  m_dlss->init(resources);
#endif

  // #OPTIX - Create the OptiX denoiser
#if defined(USE_OPTIX_DENOISER)
  m_optix->init(resources);
#endif

  // #OIDN - Create the vk_oidn context (compute pipelines); the network follows the size
#if defined(USE_OIDN_DENOISER)
  m_oidn->init(resources);
#endif

  m_handoff.init(resources);
}

//--------------------------------------------------------------------------------------------------
// Register command line parameters for the PathTracer
void PathTracer::registerParameters(SettingsRegistry* settings, std::function<void()> restart)
{
  m_settingsRegistry = settings;  // the Settings panel asks it which values still hold their default
  // PathTracer-specific settings. Persist marks what survives a restart (see settings_registry.hpp).
  // Bounds mirror the UI sliders so CLI and benchmark sequences accept the same range the UI does:
  //   ptMaxDepth  -> "Max Depth" slider in showUI() (0..100)
  //   ptSamples   -> "Samples per Frame" slider in onUIRender() (MIN_SAMPLES_PER_PIXEL..MAX_SAMPLES_PER_PIXEL);
  //                  the adaptive-sampling autopilot also clamps to the same range at runtime.
  settings->add({"ptMaxDepth", "PathTracer: Maximum ray depth"}, &m_pushConst.maxDepth, Persist::eYes, 0, 100);
  settings->add({.name            = "ptSamples",
                 .help            = "PathTracer: Samples per pixel traced each frame (see ptMaxSamples for the total)",
                 .callbackSuccess = [this](const nvutils::ParameterBase* const) { m_adaptiveSampling = false; }},
                &m_pushConst.numSamples, Persist::eYes, MIN_SAMPLES_PER_PIXEL, MAX_SAMPLES_PER_PIXEL);
  settings->add({"ptFireflyClamp", "PathTracer: Firefly clamp: 0 = off, above 0 = threshold, -1 = Auto (sized to the environment and lights)"},
                &m_fireflyClamp, Persist::eYes);
  // Not persisted: a different value only changes the noise pattern, which nobody wants carried into the next session.
  settings->add({"ptSeed",
                 "PathTracer: Random sequence (0 = default); another value gives statistically independent noise, "
                 "e.g. for a reference image compared against a test render"},
                &m_pushConst.seed, Persist::eNo);
  settings->add({"ptTexGradScale", "PathTracer: Ray-footprint gradient scale (0=mip0, 1=physical)"},
                &m_pushConst.texGradScale, Persist::eYes, 0.0F, 1.0F);
  settings->add({"ptAperture", "PathTracer: Camera aperture"}, &m_pushConst.aperture, Persist::eYes, 0.0F, 1.0F);
  settings->add({"ptFocalDistance", "PathTracer: Focal distance"}, &m_pushConst.focalDistance, Persist::eYes);
  settings->add({"ptShadowTransmission", "PathTracer: Let shadow rays pass through transmissive surfaces (biased approximation)"},
                &m_shadowTransmission, Persist::eYes);
  settings->add({"ptAutoFocus", "PathTracer: Enable auto focus"}, &m_autoFocus, Persist::eYes);
  m_caustics.registerParameters(settings, std::move(restart));
  settings->add({"ptTechnique", "PathTracer: Rendering technique [RayQuery:0, RayTracing:1]"}, (int*)&m_renderTechnique,
                Persist::eYes, 0, 1);
  // SER is a specialization constant of both path-tracing pipelines, so a change is picked up by
  // ensureShadersAndPipelines() on the next frame -- which is what makes it settable mid-run from a
  // benchmark sequence, not just on the command line. Silently ignored when the device lacks SER.
  settings->add({"ptUseSER", "PathTracer: Use Shader Execution Reordering (ignored if unsupported)"}, &m_useSER, Persist::eYes);
  settings->add({"ptAdaptiveSampling", "PathTracer: Enable adaptive sampling"}, &m_adaptiveSampling, Persist::eYes);
  settings->add({.name = "ptPerformanceTarget",
                 .help = "PathTracer: Auto SPP target [Interactive:0, Balanced:1, Quality:2, MaxQuality:3, Throughput:4]. "
                         "Default: Balanced, Throughput in headless runs",
                 .callbackSuccess = [this](const nvutils::ParameterBase* const) { restartAdaptiveSampling(); }},
                (int*)&m_performanceTarget, Persist::eYes, 0, 4);
#if defined(USE_DLSS)
  m_dlss->registerParameters(settings);
#endif

#if defined(USE_OPTIX_DENOISER)
  m_optix->registerParameters(settings);
#endif

#if defined(USE_OIDN_DENOISER)
  m_oidn->registerParameters(settings);
#endif
  m_handoff.registerParameters(settings);
}


//--------------------------------------------------------------------------------------------------
// Destroy the resources
void PathTracer::onDetach(Resources& resources)
{
  // Wait for any background compile to finish before destroying the Vulkan objects it owns.
  if(m_compileThread.joinable())
    m_compileThread.join();
  finishPrefetch(resources);  // its pipeline build uses the pipeline layout destroyed below

  resources.allocator.destroyBuffer(m_sbtBuffer);
  resources.allocator.destroyBuffer(m_depthCopyBuffer);
  resources.allocator.destroyBuffer(m_cameraMediumBuffer);
  resources.allocator.destroyBuffer(m_shadowCatcherBuffer);
  m_depthStaging.deinit();

#if defined(USE_DLSS)
  m_dlss->deinit(resources);
#endif

#if defined(USE_OPTIX_DENOISER)
  m_optix->deinit(resources);
#endif
#if defined(USE_OIDN_DENOISER)
  m_oidn->deinit(resources);
#endif
  m_handoff.deinit(resources);
  vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
  vkDestroyShaderModule(m_device, m_shaderModule, nullptr);
  vkDestroyPipeline(m_device, m_rtxPipeline, nullptr);
  vkDestroyPipeline(m_device, m_rqPipeline, nullptr);
  for(size_t i = 0; i < m_causticPipelines.size(); i++)
    vkDestroyPipeline(m_device, m_causticPipelines[i].pipeline, nullptr);
  m_causticPipelines.clear();
  m_caustics.deinit(resources);
  destroyVariantCache(resources);
  m_pipelineCache.deinit();
}

//--------------------------------------------------------------------------------------------------
// Resize the G-Buffer and the renderers
void PathTracer::onResize(VkCommandBuffer cmd, const VkExtent2D& /*size*/, Resources& resources)
{
  updateDepthStaging(cmd, resources);
  updateDlssResources(cmd, resources);
  updateOptiXResources(cmd, resources);
#if defined(USE_OIDN_DENOISER)
  m_oidn->updateSize(cmd, resources.gBuffers.getSize());
#endif
  m_handoff.onResize(cmd, resources.gBuffers.getSize());
#if defined(USE_DLSS)
  m_dlss->notifyReset();  // viewport size changed -> reseed jitter sequence + drop NGX history
#endif
}

//--------------------------------------------------------------------------------------------------
// Scene was destroyed/replaced; reset per-scene transient state.
void PathTracer::onSceneInvalidated(Resources& /*resources*/)
{
#if defined(USE_DLSS)
  m_dlss->notifyReset();
#endif
}

void PathTracer::notifyDlssContentReset(Resources& /*resources*/)
{
#if defined(USE_DLSS)
  // Material/light appearance change (e.g. KHR_interactivity texture-transform pointer/set) isn't
  // describable by motion vectors - discard DLSS's temporal history so the new content doesn't
  // blend with stale history at the same screen location. See docs/denoising.md.
  m_dlss->notifyReset();
#endif
}

void PathTracer::updateDlssResources(VkCommandBuffer cmd, Resources& resources)
{
#if defined(USE_DLSS)
  NVVK_DBG_SCOPE(cmd);  // <-- Helps to debug in NSight
  VkExtent2D size = resources.gBuffers.getSize();
  m_dlss->updateSize(cmd, resources, size);
  m_dlss->setResources();
  m_dlss->setOutputImage(resources.gBuffers.getColorImage(Resources::eImgRendered),
                         resources.gBuffers.getColorAttachmentView(Resources::eImgRendered),
                         resources.gBuffers.getColorFormat(Resources::eImgRendered));
#if defined(USE_DLSSNR)
  m_dlss->setNrImage(resources.gBuffers.getColorImage(Resources::eImgTonemapped),
                     resources.gBuffers.getColorAttachmentView(Resources::eImgTonemapped),
                     resources.gBuffers.getColorFormat(Resources::eImgTonemapped));
#endif
#endif
}

void PathTracer::updateOptiXResources(VkCommandBuffer cmd, Resources& resources)
{
#if defined(USE_OPTIX_DENOISER)
  NVVK_DBG_SCOPE(cmd);  // <-- Helps to debug in NSight
  VkExtent2D size = resources.gBuffers.getSize();
  m_optix->updateSize(cmd, size);
#endif
}

//--------------------------------------------------------------------------------------------------
// The settings a tab shows right now (see TabSettings)
PathTracer::TabSettings PathTracer::tabSettings(SettingsTab tab, const Resources& resources) const
{
  TabSettings shown;
  switch(tab)
  {
    case SettingsTab::eSampling:
      shown.add(&resources.settings.maxSamples);
      shown.add(&m_adaptiveSampling);
      if(m_adaptiveSampling)
        shown.add(&m_performanceTarget);
      else
        shown.add(&m_pushConst.numSamples);
      break;
    case SettingsTab::eTransport:
      shown.add(&m_pushConst.maxDepth);
      shown.add(&m_fireflyClamp);
      shown.add(&m_shadowTransmission);
      shown.add(&resources.settings.cameraMedium);
      if(resources.settings.cameraMedium == CameraMediumMode::eOn)
        shown.add(&resources.settings.cameraMediumMaterial);
      break;
    case SettingsTab::eCaustics:
      m_caustics.forEachShownSetting([&shown](const void* settingStorage) { shown.add(settingStorage); });
      break;
    case SettingsTab::eLens:
      shown.add(&m_pushConst.aperture);
      shown.add(&m_autoFocus);
      if(!m_autoFocus)
        shown.add(&m_pushConst.focalDistance);
      // The infinite plane's controls sit in this tab too. Not its height: it follows the scene
      // (the bottom of its bounds), so the declared default is not what it should return to
      shown.add(&resources.settings.useInfinitePlane);
      if(resources.settings.useInfinitePlane)
      {
        shown.add(&resources.settings.isShadowCatcher);
        if(resources.settings.isShadowCatcher)
          shown.add(&resources.settings.catcherReflection);
        shown.add(&resources.settings.infinitePlaneBaseColor);
        shown.add(&resources.settings.infinitePlaneMetallic);
        shown.add(&resources.settings.infinitePlaneRoughness);
      }
      break;
    default:  // eAdvanced
      shown.add(&m_renderTechnique);
      if(m_supportSER && m_renderTechnique == RenderTechnique::RayTracing)  // as in uiAdvancedTab()
        shown.add(&m_useSER);
      shown.add(&resources.settings.optimalShader);
      shown.add(&m_pushConst.texGradScale);
      break;
  }
  return shown;
}

//--------------------------------------------------------------------------------------------------
// True when a value the tab shows differs from its default
bool PathTracer::isTabChanged(SettingsTab tab, const Resources& resources) const
{
  if(m_settingsRegistry == nullptr)
    return false;
  const TabSettings shown = tabSettings(tab, resources);
  for(int i = 0; i < shown.count; i++)
  {
    if(!m_settingsRegistry->isDefault(shown.storage[i]))
      return true;
  }
  return false;
}

// Puts the values the tab shows back to their defaults
void PathTracer::resetTab(SettingsTab tab, Resources& resources)
{
  if(m_settingsRegistry == nullptr)
    return;
  // A reset can reveal a setting its parent hid (Performance Target once Auto SPP is back on): look again
  // until what the tab shows is all default. Each pass resets at least one value, and a parent shows
  // at most a few children, so a few passes end it.
  for(int pass = 0; pass < 4; pass++)
  {
    const TabSettings shown    = tabSettings(tab, resources);
    bool              anyReset = false;
    for(int i = 0; i < shown.count; i++)
    {
      if(!m_settingsRegistry->isDefault(shown.storage[i]))
      {
        m_settingsRegistry->resetToDefault(shown.storage[i]);
        anyReset = true;
      }
    }
    if(!anyReset)
      break;
  }
  if(tab == SettingsTab::eSampling)
    restartAdaptiveSampling();
}

//--------------------------------------------------------------------------------------------------
bool PathTracer::uiSamplingTab(Resources& resources)
{
  namespace PE = nvgui::PropertyEditor;
  bool changed = false;
  if(!PE::begin())
    return changed;

  // Bounds mirror the ptMaxSamples registration in GltfRenderer
  PE::SliderInt("Max Samples", &resources.settings.maxSamples, 1, 1000000, "%d spp", ImGuiSliderFlags_Logarithmic,
                "Stop accumulating once the image holds this many samples per pixel");

  ImGui::BeginDisabled(isDlssEveryFrame());
  PE::Checkbox("Auto SPP", &m_adaptiveSampling,
               "After each camera move Auto SPP adds one sample per frame until the path-trace GPU time "
               "reaches the target, then holds the count while the view is still. It steps down if frames "
               "run over the target.");
  ImGui::EndDisabled();
  if(isDlssEveryFrame())
  {
    ImGui::SameLine();
    ImGui::TextDisabled("(DLSS disabled)");
  }
  else if(m_adaptiveSampling)
  {
    ImGui::SameLine();
    if(m_performanceTarget == PerformanceTarget::eThroughput)
      ImGui::TextDisabled(m_throughputSearch.settled() ? "held: fastest" : "searching");
    else
      ImGui::TextDisabled(m_frameRateControl.held() ? "held: at target" : "climbing");
  }

  if(m_adaptiveSampling)
  {
    const char* targets[] = {"Interactive (60 FPS)", "Balanced (30 FPS)", "Quality (15 FPS)", "Max Quality (10 FPS)",
                             "Max Throughput (offline)"};
    int         currentTarget = static_cast<int>(m_performanceTarget);
    if(PE::Combo("Performance Target", &currentTarget, targets, IM_ARRAYSIZE(targets), -1,
                 "Frame rate Auto SPP aims at. Max Throughput finds the samples per frame with the lowest frame "
                 "time per sample, for renders nobody interacts with (the headless default)"))
    {
      m_performanceTarget = static_cast<PerformanceTarget>(currentTarget);
      restartAdaptiveSampling();
    }
  }
  if(!m_adaptiveSampling || isDlssEveryFrame())
  {
    // Set by hand, or, with DLSS, showing the count it traces (ptSamples keeps the hand-set one)
    const bool samplesByHand = !m_adaptiveSampling && !isDlssEveryFrame();
    int        shownSamples  = samplesPerFrame();
    ImGui::BeginDisabled(!samplesByHand);
    PE::SliderInt("Samples per Frame", samplesByHand ? &m_pushConst.numSamples : &shownSamples, MIN_SAMPLES_PER_PIXEL,
                  MAX_SAMPLES_PER_PIXEL, "%d", 0,
                  "Samples per pixel traced each frame. A frame traces fewer to land on Max Samples or an "
                  "--outputSamples count");
    ImGui::EndDisabled();
    if(isDlssEveryFrame())
    {
      ImGui::SameLine();
      ImGui::TextDisabled("(DLSS: 1 spp)");
    }
  }
  PE::end();
  return changed;
}

//--------------------------------------------------------------------------------------------------
bool PathTracer::uiTransportTab(Resources& resources)
{
  namespace PE = nvgui::PropertyEditor;
  bool changed = false;
  if(!PE::begin())
    return changed;

  changed |= PE::SliderInt("Max Depth", &m_pushConst.maxDepth, 0, 100, "%d", 0, "Maximum number of bounces");
  // Off, User or Auto: one setting. 0 is Off, above 0 the user's value (kept until the user edits it), below 0 Auto,
  // the value sized to the scene. Switching to User from Off or Auto starts from the value Auto has now.
  const float autoClamp = autoFireflyClamp;
  const bool  isOff     = m_fireflyClamp == 0.0F;
  const bool  isAuto    = m_fireflyClamp < 0.0F;
  const bool  isUser    = m_fireflyClamp > 0.0F;
  changed |= PE::entry(
      "FireFly Clamp",
      [this, autoClamp, isOff, isUser, isAuto] {
        bool picked = false;
        if(ImGui::RadioButton("Off", isOff) && !isOff)
        {
          m_fireflyClamp = 0.0F;
          picked         = true;
        }
        ImGui::SameLine();
        if(ImGui::RadioButton("User", isUser) && !isUser)
        {
          m_fireflyClamp = autoClamp > 0.0F ? autoClamp : 10.0F;
          picked         = true;
        }
        ImGui::SameLine();
        if(ImGui::RadioButton("Auto", isAuto) && !isAuto)
        {
          m_fireflyClamp = FIREFLY_CLAMP_AUTO;
          picked         = true;
        }
        nvgui::tooltip(fmt::format("Auto, now {:.4g}: the environment's luminance integral times the HDR intensity, plus the\n"
                                   "sun and the lights. Refreshed when the environment, the scene, the lights or the HDR\n"
                                   "intensity change. Removes fireflies, at the cost of dimming bright highlights.",
                                   autoClamp)
                           .c_str());
        return picked;
      },
      "Off: no clamp. User: the value below, kept as it is. Auto: a value sized to the light in the scene,\n"
      "refreshed when the environment, the scene, the lights or the HDR intensity change.");
  // Auto and Off only show their value: the slider edits the user's value
  float shownClamp = isAuto ? autoClamp : std::max(m_fireflyClamp, 0.0F);
  ImGui::BeginDisabled(!isUser);
  if(PE::SliderFloat("Clamp Value", &shownClamp, 0.0F, 100.0F, "%.4g", 0,
                     "Samples brighter than this are scaled down: removes fireflies, and dims the glossy\n"
                     "highlights of lights brighter than it. Editable in User."))
  {
    m_fireflyClamp = std::max(shownClamp, 1e-3F);  // stays User: Off is the Off choice
    changed        = true;
  }
  ImGui::EndDisabled();
  if(isUser && m_fireflyClamp < autoClamp)
  {
    PE::entry("", [autoClamp] {
      ImGui::TextColored(ImVec4(0.95F, 0.65F, 0.2F, 1.0F), "below Auto (%.4g)", autoClamp);
      nvgui::tooltip(
          "The clamp is below the light level of the scene: bright highlights are dimmed.\n"
          "A new HDR, a brighter sun or a new light can leave a user value too low: Auto is refreshed for them.");
      return false;
    });
  }
  changed |= PE::Checkbox("Shadow Transmission", &m_shadowTransmission,
                          "Let shadow rays pass straight through transmissive surfaces (KHR_materials_transmission).\n"
                          "Biased approximation: brightens what lies behind glass but ignores refraction,\n"
                          "so caustics are not focused. When disabled, transmissive surfaces block shadow rays\n"
                          "and light through them comes only from BSDF sampling: no approximation, but caustics\n"
                          "from small or punctual lights (sun, point, spot, directional) are missing.");
  const char* cameraMediumModes[] = {"Auto", "On", "Off"};
  int         cameraMediumMode    = static_cast<int>(resources.settings.cameraMedium);
  if(PE::Combo("Camera Medium", &cameraMediumMode, cameraMediumModes, IM_ARRAYSIZE(cameraMediumModes), -1,
               "The KHR_materials_volume medium (fog, water, tinted glass) the camera starts in.\n"
               "Auto: found by following the centre camera ray to the nearest volume surface hit from behind.\n"
               "On: the camera is in the volume material picked below, whatever the ray meets.\n"
               "Off: the camera is in clear air.\n"
               "Turn it off if the scene renders black when a volume surface (e.g. a windshield) is at the\n"
               "centre of the view: the asset's winding makes it look like the camera is inside it.\n"
               "Turn it on when Auto cannot tell, e.g. under water looking up at the sky."))
  {
    resources.settings.cameraMedium = static_cast<CameraMediumMode>(cameraMediumMode);
    changed                         = true;
  }
  if(resources.settings.cameraMedium == CameraMediumMode::eOn)
  {
    // The picked material, or the first volume one: constant time, this runs every frame
    const int picked = resources.cameraMediumMaterial(resources.settings.cameraMediumMaterial);
    if(picked < 0)
    {
      PE::entry("Medium", [] {
        ImGui::TextDisabled("No KHR_materials_volume material in the scene");
        return false;
      });
    }
    else
    {
      const auto label = [&](int index) {
        const std::string& name = resources.getScene()->getModel().materials[index].name;
        return fmt::format("{}: {}", index, name.empty() ? "(unnamed)" : name);
      };
      changed |= PE::entry(
          "Medium",
          [&] {
            bool changedPick = false;
            ImGui::SetNextItemWidth(-FLT_MIN);
            if(ImGui::BeginCombo("##CameraMedium", label(picked).c_str()))
            {
              // A scene can have 500k materials: list the volume ones once per opening, and name only
              // the rows in view
              if(ImGui::IsWindowAppearing() || m_volumeMaterialList.empty())
                m_volumeMaterialList = resources.volumeMaterials();
              ImGuiListClipper clipper;
              clipper.Begin(static_cast<int>(m_volumeMaterialList.size()));
              while(clipper.Step())
              {
                for(int row = clipper.DisplayStart; row < clipper.DisplayEnd; row++)
                {
                  const int index = m_volumeMaterialList[row];
                  if(ImGui::Selectable(label(index).c_str(), index == picked))
                  {
                    resources.settings.cameraMediumMaterial = index;
                    changedPick                             = true;
                  }
                }
              }
              ImGui::EndCombo();
            }
            else
              m_volumeMaterialList.clear();
            return changedPick;
          },
          "The volume material the camera is in (the absorption and scattering of that material).");
    }
  }
  PE::end();
  return changed;
}

//--------------------------------------------------------------------------------------------------
bool PathTracer::uiCausticsTab()
{
  namespace PE = nvgui::PropertyEditor;
  bool changed = false;
  if(!PE::begin())
    return changed;
  changed |= m_caustics.onUiSettings();
  PE::end();
  return changed;
}

//--------------------------------------------------------------------------------------------------
bool PathTracer::uiLensTab(Resources& resources, float apertureMax)
{
  namespace PE = nvgui::PropertyEditor;
  bool changed = false;
  if(!PE::begin())
    return changed;

  changed |= PE::SliderFloat("Aperture", &m_pushConst.aperture, 0.0f, apertureMax, "%5.9f",
                             ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_NoRoundToFormat, "Out-of-focus effect");
  changed |= PE::Checkbox("Auto Focus", &m_autoFocus, "Use interest position");
  if(!m_autoFocus)
  {
    changed |= PE::DragFloat("Focal Distance", &m_pushConst.focalDistance, 100.0f, 0.0f, 1000000.0f, "%5.9f",
                             ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_NoRoundToFormat, "Distance to focal point");
    m_pushConst.focalDistance = std::max(0.000000001f, m_pushConst.focalDistance);
  }

  changed |= PE::Checkbox("Infinite Plane", (bool*)&resources.settings.useInfinitePlane);
  if(resources.settings.useInfinitePlane)
  {
    changed |= PE::Checkbox("Shadow Catcher", (bool*)&resources.settings.isShadowCatcher);
    if(resources.settings.isShadowCatcher)
      changed |= PE::Checkbox("Catcher Reflections", (bool*)&resources.settings.catcherReflection,
                              "The ground also reflects the scene, using its metallic and roughness below. "
                              "Costs an extra ray per catcher sample.");
    const float extentY =
        (resources.getScene() && resources.getScene()->valid()) ? resources.getScene()->getSceneBounds().extents().y : 10.0f;
    if(PE::treeNode("Infinite Plane Settings"))
    {
      changed |= PE::SliderFloat("Height", &resources.settings.infinitePlaneDistance, -extentY, extentY, "%5.9f",
                                 ImGuiSliderFlags_NoRoundToFormat, "Distance to infinite plane");
      changed |= uicolor::colorEdit3Linear("Color", glm::value_ptr(resources.settings.infinitePlaneBaseColor),
                                           "Infinite-plane base color (shown/edited in linear; swatch/wheel perceptual).");
      changed |= PE::SliderFloat("Metallic", &resources.settings.infinitePlaneMetallic, 0.0f, 1.0f);
      changed |= PE::SliderFloat("Roughness", &resources.settings.infinitePlaneRoughness, 0.0f, 1.0f);
      PE::treePop();
    }
  }
  PE::end();
  return changed;
}

//--------------------------------------------------------------------------------------------------
bool PathTracer::uiAdvancedTab(Resources& resources)
{
  namespace PE = nvgui::PropertyEditor;
  bool changed = false;
  if(!PE::begin())
    return changed;

  // Rendering technique selector
  const char* techniques[] = {"Compute / Ray Query", "Ray Tracing Pipeline"};
  int         current      = static_cast<int>(m_renderTechnique);
  ImGui::BeginDisabled(!m_supportRayQuery);
  if(PE::Combo("Rendering Pipeline", &current, techniques, IM_ARRAYSIZE(techniques)))
  {
    m_renderTechnique = static_cast<RenderTechnique>(current);
    changed           = true;
  }
  ImGui::EndDisabled();
  if(!m_supportRayQuery)
  {
    ImGui::SameLine();
    ImGui::TextDisabled("(Ray Query unsupported on this driver)");
  }
  nvgui::tooltip(
      "Both Ray Query and Ray Tracing use hardware accelerated ray tracing."
      "Ray Query uses a compute shader interface, while Ray Tracing uses the dedicated RTX pipeline.");

  if(m_supportSER && m_renderTechnique == RenderTechnique::RayTracing)
  {
    // The toggle only records the wish; ensureShadersAndPipelines() drops the pipelines built with
    // the old value on the next frame. That path also covers --ptUseSER and the ray-query
    // pipeline, which this checkbox used to leave stale.
    changed |= PE::Checkbox("Use SER", &m_useSER, "Use shader execution reorder");
  }

  // Scene-aware shader optimization.
  // One row: the checkbox, then the optimized shader's state (PE::entry starts a row of its own)
  PE::entry(
      "Optimize Shader",
      [this, &resources] {
        const bool toggled = ImGui::Checkbox("###Optimize Shader", &resources.settings.optimalShader);
        if(resources.settings.optimalShader)
        {
          ImGui::SameLine();
          switch(getShaderStatus(resources))
          {
            case ShaderStatus::eFailed:
              ImGui::TextDisabled("failed to compile (see the log; Reload Shaders retries)");
              break;
            case ShaderStatus::eBuilding:
              ImGui::TextDisabled("building in the background...");
              break;
            default:
              ImGui::TextDisabled("active");
              break;
          }
        }
        return toggled;
      },
      "Compile the shader with only the features the scene uses, for better performance.\n"
      "It builds in the background; the all-features shader renders the same image meanwhile,\n"
      "and the optimized one swaps in once built, without restarting the accumulation.");

#if !defined(NDEBUG)
  // Status line : which scene features are active (informational)
  if(resources.settings.optimalShader)
  {
    const auto&       fs           = resources.currentFeatureSet;
    const std::string usedFeatures = fs.toString();
    std::string sceneExtTooltip = fmt::format("Active scene feature(s): {}", usedFeatures.empty() ? "none" : usedFeatures);
    nvgui::tooltip(sceneExtTooltip.c_str(), true);
    std::string featureGatesTooltip = fmt::format("Feature gates: Transmission: {}, Volume: {}, Scatter: {}, DLSS Guide: {}",
                                                  fs.has(nvvkgltf::SceneFeatureSet::eTransmission) ? "ON" : "off",
                                                  fs.has(nvvkgltf::SceneFeatureSet::eVolume) ? "ON" : "off",
                                                  fs.has(nvvkgltf::SceneFeatureSet::eScatter) ? "ON" : "off",
                                                  fs.has(nvvkgltf::SceneFeatureSet::eDlssGuide) ? "ON" : "off");
    nvgui::tooltip(featureGatesTooltip.c_str(), true);
  }
#endif

  changed |= PE::SliderFloat("Texture LOD", &m_pushConst.texGradScale, 0.0f, 1.0f, "%.2f", 0,
                             "Ray-footprint gradient scale for texture LOD.\n"
                             "0 = always mip 0 (default: sharpest, relies on MC accumulation for AA).\n"
                             "1 = full physically-derived LOD (may look soft at distance).");
  PE::end();
  return changed;
}

//--------------------------------------------------------------------------------------------------
// The Settings panel: a tab per concern (the progress is in the status bar). A tab carries a dot while a value
// in it differs from its default; right-click the tab to reset it. The gear tab at the right holds
// what rarely changes.
bool PathTracer::onUIRender(Resources& resources)
{
  // Setting the aperture max slider value, based on the scene size
  float sceneRadius =
      (resources.getScene() && resources.getScene()->valid()) ? resources.getScene()->getSceneBounds().radius() : 1.0f;
  float scaleFactor = std::log(sceneRadius);
  scaleFactor       = std::max(scaleFactor, 0.0f);   // Prevent negative values when the scene is small
  float apertureMax = 0.0001f + scaleFactor * 5.0f;  // Minimum max aperture is 0.0001

  bool changed = false;

  const TabDesc tabs[] = {
      {SettingsTab::eSampling, "Sampling  ", "Sampling", ImGuiTabItemFlags_None, nullptr},
      {SettingsTab::eTransport, "Transport  ", "Transport", ImGuiTabItemFlags_None, nullptr},
      {SettingsTab::eCaustics, "Caustics  ", "Caustics", ImGuiTabItemFlags_None, nullptr},
      {SettingsTab::eLens, "Lens  ", "Lens", ImGuiTabItemFlags_None, nullptr},
      {SettingsTab::eAdvanced, ICON_MS_SETTINGS "  ", "Advanced", ImGuiTabItemFlags_Trailing, "Advanced"},
  };
  const int tabCount = static_cast<int>(sizeof(tabs) / sizeof(tabs[0]));

  int changedTabs = 0;
  if(ImGui::BeginTabBar("##pathTracerTabs"))
  {
    for(int tabIndex = 0; tabIndex < tabCount; tabIndex++)
    {
      const TabDesc& t     = tabs[tabIndex];
      const bool     dirty = isTabChanged(t.tab, resources);
      changedTabs += dirty ? 1 : 0;

      const std::string label = fmt::format("{}###{}", t.label, t.id);
      const bool        open  = ImGui::BeginTabItem(label.c_str(), nullptr, t.flags);
      if(dirty)
      {
        const ImVec2 itemMin = ImGui::GetItemRectMin();
        const ImVec2 itemMax = ImGui::GetItemRectMax();
        const float  radius  = ImGui::GetFontSize() * 0.2F;
        ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(itemMax.x - radius - ImGui::GetStyle().FramePadding.x,
                                                           0.5F * (itemMin.y + itemMax.y)),
                                                    radius, IM_COL32(227, 163, 59, 255));
      }
      if(t.hint)
        nvgui::tooltip(t.hint);
      if(ImGui::BeginPopupContextItem())
      {
        if(ImGui::MenuItem("Reset tab to defaults", nullptr, false, dirty))
        {
          resetTab(t.tab, resources);
          changed = true;
        }
        ImGui::EndPopup();
      }
      if(!open)
        continue;

      switch(t.tab)
      {
        case SettingsTab::eSampling:
          changed |= uiSamplingTab(resources);
          break;
        case SettingsTab::eTransport:
          changed |= uiTransportTab(resources);
          break;
        case SettingsTab::eCaustics:
          changed |= uiCausticsTab();
          break;
        case SettingsTab::eLens:
          changed |= uiLensTab(resources, apertureMax);
          break;
        default:
          changed |= uiAdvancedTab(resources);
          break;
      }
      ImGui::EndTabItem();
    }
    ImGui::EndTabBar();
  }
  if(changedTabs > 0)
  {
    ImGui::TextDisabled("%d tab%s changed from default", changedTabs, changedTabs > 1 ? "s" : "");
    ImGui::SameLine();
    if(ImGui::SmallButton("Reset all"))
    {
      for(int tabIndex = 0; tabIndex < tabCount; tabIndex++)
        resetTab(tabs[tabIndex].tab, resources);
      changed = true;
    }
  }

  ImGui::Spacing();
  if(ImGui::CollapsingHeader("AI Denoisers", ImGuiTreeNodeFlags_DefaultOpen))
  {
#if defined(USE_DLSS)
    bool dlssChanged = m_dlss->onUiActivation(resources);
#if defined(USE_DLSSNR)
    dlssChanged |= m_dlss->onUiNrActivation();
#endif
#else
    ImGui::TextDisabled("DLSS is not enabled.");
    nvsamples::HelpMarker("Define USE_DLSS in CMake to enable DLSS support.");
#endif

#if defined(USE_OPTIX_DENOISER)
    changed |= m_optix->onUiActivation(resources);
#else
    ImGui::TextDisabled("OptiX Denoiser is not enabled.");
    nvsamples::HelpMarker("Define USE_OPTIX_DENOISER in CMake to enable OptiX denoiser support.");
#endif

#if defined(USE_OIDN_DENOISER)
    changed |= m_oidn->onUiActivation(resources);
#else
    ImGui::TextDisabled("OIDN Denoiser is not enabled.");
    nvsamples::HelpMarker("Set USE_OIDN_DENOISER in CMake to enable the vk_oidn denoiser.");
#endif

    // DLSS-RR with OptiX or OIDN: how DLSS's image hands off to theirs
    if(isDlssEnabled() && isAccumulationDenoiserEnabled())
      m_handoff.onUi();

    ImGui::Spacing();

#if defined(USE_DLSS)
    dlssChanged |= m_dlss->onUiSettings(resources);
#if defined(USE_DLSSNR)
    dlssChanged |= m_dlss->onUiNrSettings();
#endif
    changed |= dlssChanged;
#endif
#if defined(USE_OPTIX_DENOISER)
    changed |= m_optix->onUiSettings(resources);
#endif
#if defined(USE_OIDN_DENOISER)
    changed |= m_oidn->onUiSettings(resources);
#endif

    ImGui::Spacing();

#if defined(USE_OPTIX_DENOISER)
    changed |= m_optix->onUiPreview(resources);
#endif
#if defined(USE_OIDN_DENOISER)
    changed |= m_oidn->onUiPreview(resources);
#endif
#if defined(USE_DLSS)
    changed |= m_dlss->onUiGuideBuffers();
#endif
  }
  return changed;
}

//--------------------------------------------------------------------------------------------------
// What the live shader / pipeline lack for the current settings. Called every rendered frame, so it
// stays cheap: build the wanted key, then one lock and a handful of compares.
PathTracer::PendingCompileWork PathTracer::getPendingCompileWork(const Resources& resources)
{
  const VariantKey wanted = makeVariantKey(resources);
  const bool       useSER = m_useSER && m_supportSER;

  std::lock_guard<std::mutex> lock(m_compileMutex);
  const VkPipeline            live = (m_renderTechnique == RenderTechnique::RayQuery) ? m_rqPipeline : m_rtxPipeline;
  return {
      .recompile     = !wanted.sameShader(m_compiled),
      .stalePipeline = useSER != m_pipelineUseSER || wanted.dlssTransparency != m_compiled.dlssTransparency
                       || wanted.shadowCatcher != m_compiled.shadowCatcher || wanted.catcherLightSamples != m_compiled.catcherLightSamples,
      .missingPipeline = live == VK_NULL_HANDLE,
  };
}

bool PathTracer::wantOpacityMicromapShader(const Resources& resources)
{
  return resources.sceneVk.opacityMicromap().hasAny();
}

//--------------------------------------------------------------------------------------------------
// Ensure shader binaries and the selected technique pipeline are available. Runs on the compile
// worker (or inline when headless); getPendingCompileWork() says what is missing.
void PathTracer::ensureShadersAndPipelines(Resources& resources)
{
  m_useSER = m_useSER && m_supportSER;  // a device without SER support can never turn it on

  // The wanted variant may be the one the prefetch is building
  finishPrefetch(resources);

  // A shader macro changed (wireframe, visualization, opacity micromaps, optimal mode and the
  // scene's feature set, DLSS, denoiser guides). compileShader() also destroys the pipelines built from the old shader.
  PendingCompileWork work = getPendingCompileWork(resources);
  if(work.recompile)
  {
    VariantKey compiled;
    {
      std::lock_guard<std::mutex> lock(m_compileMutex);
      compiled = m_compiled;
    }
    LOGI("[PathTracer] Shader recompile: %s\n", compiled.shaderDiff(makeVariantKey(resources)).c_str());
    if(m_busyWindow)
      m_busyWindow->setReason("Compiling Slang shaders...");
    compileShader(resources);
    work = getPendingCompileWork(resources);
  }

  // SER (--ptUseSER / the UI checkbox), the DLSS transparency mode (--dlssTransparency / the UI
  // combo) and the shadow catcher are pipeline specialization constants, not shader macros, so a
  // change to any of them needs no recompile -- only the pipelines built with the old values have
  // to go. The SBT is generated from the RTX pipeline, so it goes with it.
  if(work.stalePipeline)
  {
    // SYNC NOTE: pipelines may still be in use by the previous frame.
    NVVK_CHECK(vkQueueWaitIdle(resources.app->getQueue(0).queue));
    const VariantKey wantedKey = makeVariantKey(resources);
    {
      std::lock_guard<std::mutex> lock(m_compileMutex);
      vkDestroyPipeline(m_device, m_rqPipeline, nullptr);
      vkDestroyPipeline(m_device, m_rtxPipeline, nullptr);
      m_rqPipeline                   = VK_NULL_HANDLE;
      m_rtxPipeline                  = VK_NULL_HANDLE;
      m_pipelineUseSER               = m_useSER;
      m_compiled.dlssTransparency    = wantedKey.dlssTransparency;
      m_compiled.shadowCatcher       = wantedKey.shadowCatcher;
      m_compiled.catcherLightSamples = wantedKey.catcherLightSamples;
      resources.allocator.destroyBuffer(m_sbtBuffer);
      m_sbtBuffer  = {};
      m_sbtRegions = {};
    }
    work = getPendingCompileWork(resources);
  }

  if(work.missingPipeline)
  {
    // The sibling builds in the background meanwhile; only the live pipeline is waited for
    prefetchSiblingVariant(resources);
    if(m_renderTechnique == RenderTechnique::RayQuery)
    {
      if(m_busyWindow)
        m_busyWindow->setReason("Creating Ray Query pipeline...");
      createRqPipeline(resources);
    }
    else
    {
      if(m_busyWindow)
        m_busyWindow->setReason("Creating RTX pipeline...");
      createRtxPipeline(resources);
    }
  }
}

//--------------------------------------------------------------------------------------------------
// Launches a background worker that (re)compiles the Slang shader and builds the ray
// tracing pipeline for the currently selected technique.
void PathTracer::startAsyncCompile(Resources& resources)
{
  if(m_compileThread.joinable())
    m_compileThread.join();

  m_busyWindow->start("Preparing path tracer...");

  m_compileThread = std::thread([this, &resources]() {
    ensureShadersAndPipelines(resources);
    m_busyWindow->stop();
  });
}

//--------------------------------------------------------------------------------------------------
// Bring the live shader, pipeline, and denoiser targets in line with the settings, however those
// were changed (UI, command line, sequence script, MCP). Nothing but compares when they already
// match. Returns false when this frame must be skipped because an async build was started.
bool PathTracer::prepareFrame(Resources& resources)
{
  // A finished prefetch goes into the variant cache now, so the swap below can find it
  if(m_prefetchDone)
    finishPrefetch(resources);
  updateOptimalFallback(resources);

  // A variant already in the cache is swapped in right here: only handles move, so there is no
  // BusyWindow and no accumulation reset. Anything else goes to an async job that shows the BusyWindow.
  PendingCompileWork work = getPendingCompileWork(resources);
  if(work.any())
  {
    // SYNC NOTE: old pipelines may be in flight from the previous frame — wait before
    // they are parked, destroyed, or recreated.
    NVVK_CHECK(vkQueueWaitIdle(resources.app->getQueue(0).queue));
    if(work.recompile && tryRestoreCachedVariant(resources))
      work = getPendingCompileWork(resources);  // the cached pipelines may still need a rebuild (SER, technique)
  }

  if(work.any())
  {
    if(!resources.settings.compileInline)
    {
      startAsyncCompile(resources);
      return false;
    }
    // Automated runs compile/build synchronously so every frame they count is actually rendered.
    ensureShadersAndPipelines(resources);
  }

#if defined(USE_OPTIX_DENOISER)
  m_optix->ensureTargets(resources);
#endif
#if defined(USE_OIDN_DENOISER)
  m_oidn->ensureTargets(resources);
#endif
  return true;
}

//--------------------------------------------------------------------------------------------------
// Render the scene
void PathTracer::onRender(VkCommandBuffer cmd, Resources& resources)
{
  if(!m_supportRayQuery)
    m_renderTechnique = RenderTechnique::RayTracing;

  NVVK_DBG_SCOPE(cmd);  // <-- Helps to debug in NSight

  // A new accumulation: whether DLSS renders its frame 0 is set where it does, and any hand-off is over
  if(resources.frameCount == 0)
  {
    m_dlssFrame0 = false;
    m_handoff.cancel();
  }
  updateDlssPhase(resources);

  if(!prepareFrame(resources))
    return;

#if defined(USE_DLSS)
  // Drive the DLSS state machine.
  if(m_dlss->tick(resources))
    updateDlssResources(cmd, resources);
#endif

  // Reset display buffer to rendered on first frame: the denoised image is stale until denoised again
  if((resources.frameCount == 0)
     && (resources.settings.displayBuffer == DisplayBuffer::eOptixDenoised
         || resources.settings.displayBuffer == DisplayBuffer::eOidnDenoised))
  {
    resources.settings.displayBuffer = DisplayBuffer::eRendered;
  }

  // Handle adaptive sampling (SPP adjustment)
  updateAdaptiveSampling(resources);

  // Finding the rendering size (needed before setupPushConstant so pixelAngle can be derived).
  VkExtent2D renderingSize = resources.gBuffers.getSize();
  updateDepthStaging(cmd, resources);  // first frame: onResize may not have run yet
#if defined(USE_DLSS)
  // When DLSS is effectively enabled, use DLSS render size
  if(getEffectiveDlssEnabled(resources))
  {
    renderingSize = m_dlss->getRenderSize();
  }
#endif
#if defined(USE_OPTIX_DENOISER)
  if(getEffectiveOptixEnabled(resources) && m_optix->isUpscaleMode())
  {
    renderingSize = m_optix->getRenderSize();
  }
#endif
  m_renderSize = renderingSize;

  // Setting up the push constant
  const shaderio::PathtracePushConstant pushConst = setupPushConstant(cmd, resources, renderingSize);

  // The first frame after DLSS's: keep DLSS's image for the hand-off before the path tracer overwrites
  // it. The barrier below orders that write after the copy.
  if(m_takeover)
    if(const std::optional<DenoiserHandoff::Denoiser> denoiser = handoffDenoiser(resources))
      m_handoff.cmdCapture(cmd, resources, *denoiser);

  // Make sure buffer is ready to be used.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);

  // Every change to the camera or the scene starts a new accumulation; a scene without a medium
  // has no camera medium to find (setupPushConstant leaves the pointer null)
  if(resources.frameCount == 0 && pushConst.cameraMedium != nullptr)
    probeCameraMedium(cmd, resources, pushConst);

  // Beta caustics: the photons first, the paths add what they left
  traceCaustics(cmd, resources, pushConst);

  // Tracing the rays: Ray Query or Ray Tracing
  {
    auto timerSection = m_profiler->cmdFrameSection(cmd, pathTraceTimerName());
    traceRays(cmd, renderingSize, resources);
  }

  // Making sure the rendered image is ready to be used by tonemapper (written by ray query compute or the RTX pipeline)
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

  // Depth is only traced on the first frame (see processPixel); bring it into the depth buffer
  // before anything reads it (OptiX upscale below, overlays and picking after).
  if(m_depthViaStaging && m_depthCopyable && resources.frameCount == 0)
    cmdCopyStagedDepth(cmd, resources);

#if defined(USE_DLSS)
  // If DLSS is effectively enabled for this frame, perform denoising
  if(getEffectiveDlssEnabled(resources))
  {
    denoiseDlss(cmd, resources);
    m_dlssFrame0 = isAccumulationDenoiserEnabled();  // only on frame 0, then OptiX or OIDN takes over
  }
#endif

#if defined(USE_OPTIX_DENOISER)
  // Update OptiX auto-denoiser (only when effectively enabled)
  if(getEffectiveOptixEnabled(resources))
  {
    // OptiX runs on CUDA, outside this command buffer, where a Vulkan GPU timer reads ~0. The section's
    // GPU time is the denoiser invoke measured with CUDA events (the Vulkan copies around it excluded),
    // comparable to OIDN's; its CPU time is the host wall time, the wait for the frames in flight included.
    {
      const uint32_t denoisesBefore = m_optix->denoiseCount();
      const auto section = m_profilerTimeline ? m_profilerTimeline->frameBeginSection("Optix denoiser", &m_optixTimeProvider) :
                                                nvutils::ProfilerTimeline::FrameSectionID{};
      m_optix->updateDenoiser(resources, m_dlssFrame0, handoffEnd(resources));
      if(m_profilerTimeline)
      {
        m_optixGpuUs[section.subFrame] = (m_optix->denoiseCount() != denoisesBefore) ? 1000.0 * m_optix->lastInvokeGpuMs() : 0.0;
        m_profilerTimeline->frameEndSection(section);
      }
    }

    if(m_optix->isUpscaleMode() && resources.frameCount == 0)
    {
      auto timerSection = m_profiler->cmdFrameSection(cmd, "Optix upscale guides");
      upscaleSelectionAndDepth(cmd, resources);
    }
  }
#endif

#if defined(USE_OIDN_DENOISER)
  // OIDN auto-denoise, recorded in this frame's command buffer: no lag, no host wait
  if(getEffectiveOidnEnabled(resources))
  {
    // The image it reads includes the samples traced in this frame (not counted until updateStatistics)
    m_oidn->updateDenoiser(cmd, resources, m_profiler, m_totalSamplesAccumulated + m_frameSamples, handoffEnd(resources));
  }
#endif

  // DLSS hand-off: the image shown while OptiX or OIDN takes over from DLSS's frame 0
  {
    const std::optional<DenoiserHandoff::Denoiser> denoiser = handoffDenoiser(resources);
    m_handoff.cmdUpdate(cmd, resources,
                        {.denoiser   = denoiser ? &*denoiser : nullptr,
                         .samples    = m_totalSamplesAccumulated + m_frameSamples,
                         .handoffEnd = handoffEnd(resources)});
  }

  updateStatistics(resources);
}

//--------------------------------------------------------------------------------------------------
// Idle frames, once the accumulation is complete: the auto denoisers denoise its final image, which
// is shown from then on, if their last denoise was not of it. OptiX, one frame behind, needs this for
// every accumulation; OIDN only when the cap was lowered below it, or Auto turned on, since.
void PathTracer::onAccumulationComplete(VkCommandBuffer cmd, Resources& resources)
{
  // A background build that lands after the image is done: cache it and refresh the status line.
  // prepareFrame() is not called until the next accumulation, whose first frame swaps it in.
  if(m_prefetchDone)
  {
    finishPrefetch(resources);
    updateOptimalFallback(resources);
  }

#if defined(USE_OPTIX_DENOISER)
  if(getEffectiveOptixEnabled(resources))
    m_optix->denoiseFinal(resources);
#endif
#if defined(USE_OIDN_DENOISER)
  if(getEffectiveOidnEnabled(resources))
    m_oidn->denoiseFinal(cmd, resources, m_profiler);
#endif
}

//--------------------------------------------------------------------------------------------------
// Upscale selection ID and depth from render resolution (half) to display resolution (full).
// In OptiX 2x upscale mode the shader writes into the top-left corner of the full-res GBuffer.
// vkCmdBlitImage cannot blit an image to itself with overlapping regions, so we copy the
// half-res data to a staging image first, then blit it back at full resolution.
void PathTracer::upscaleSelectionAndDepth(VkCommandBuffer cmd, Resources& resources)
{
#if defined(USE_OPTIX_DENOISER)
  VkExtent2D srcSize = m_optix->getRenderSize();
  VkExtent2D dstSize = resources.gBuffers.getSize();

  // Copy half-res region to staging, then blit staging back to full-res destination.
  auto copyAndBlit = [cmd, &srcSize, &dstSize](VkImage image, VkImage staging, VkImageAspectFlags aspect) {
    VkImageSubresourceLayers subresource = {.aspectMask = aspect, .layerCount = 1};

    VkImageCopy copy{
        .srcSubresource = subresource,
        .dstSubresource = subresource,
        .extent         = {srcSize.width, srcSize.height, 1},
    };
    vkCmdCopyImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, staging, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);

    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

    VkOffset3D srcExtent = {int(srcSize.width), int(srcSize.height), 1};
    VkOffset3D dstExtent = {int(dstSize.width), int(dstSize.height), 1};

    VkImageBlit blit{
        .srcSubresource = subresource,
        .srcOffsets     = {{0, 0, 0}, srcExtent},
        .dstSubresource = subresource,
        .dstOffsets     = {{0, 0, 0}, dstExtent},
    };
    vkCmdBlitImage(cmd, staging, VK_IMAGE_LAYOUT_GENERAL, image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_NEAREST);
  };

  copyAndBlit(resources.gBuffers.getColorImage(Resources::eImgSelection), m_optix->getStagingSelectionImage(), VK_IMAGE_ASPECT_COLOR_BIT);
  copyAndBlit(resources.gBuffers.getDepthImage(), m_optix->getStagingDepthImage(), VK_IMAGE_ASPECT_DEPTH_BIT);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);
#endif
}

//--------------------------------------------------------------------------------------------------
// Size the depth staging image and copy buffer to the G-buffer (path-traced depth on GPUs whose
// depth format cannot be a storage image).
void PathTracer::updateDepthStaging(VkCommandBuffer cmd, Resources& resources)
{
  if(!m_depthViaStaging)
    return;
  const VkExtent2D size = resources.gBuffers.getSize();
  const VkExtent2D cur  = m_depthStaging.getSize();
  if(size.width == cur.width && size.height == cur.height && m_depthCopyBuffer.buffer != VK_NULL_HANDLE)
    return;

  NVVK_CHECK(m_depthStaging.update(cmd, size));
  resources.allocator.destroyBuffer(m_depthCopyBuffer);
  NVVK_CHECK(resources.allocator.createBuffer(m_depthCopyBuffer, VkDeviceSize(size.width) * size.height * sizeof(float),
                                              VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
  NVVK_DBG_NAME(m_depthCopyBuffer.buffer);
}

//--------------------------------------------------------------------------------------------------
// Copy the depth the path tracer wrote into m_depthStaging (R32_SFLOAT) to the G-buffer depth image.
// Core Vulkan has no direct copy between a color and a depth image, so it goes through a buffer:
// both use the same 32-bit float texel layout.
void PathTracer::cmdCopyStagedDepth(VkCommandBuffer cmd, Resources& resources)
{
  NVVK_DBG_SCOPE(cmd);
  const VkExtent2D size = resources.gBuffers.getSize();

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

  VkBufferImageCopy region{
      .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
      .imageExtent      = {size.width, size.height, 1},
  };
  vkCmdCopyImageToBuffer(cmd, m_depthStaging.getColorImage(0), VK_IMAGE_LAYOUT_GENERAL, m_depthCopyBuffer.buffer, 1, &region);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

  region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
  vkCmdCopyBufferToImage(cmd, m_depthCopyBuffer.buffer, resources.gBuffers.getDepthImage(), VK_IMAGE_LAYOUT_GENERAL, 1, &region);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

//--------------------------------------------------------------------------------------------------
// Push the descriptor set
// This is making sure our shader has the latest TLAS, and the latest output images
void PathTracer::pushDescriptorSet(VkCommandBuffer cmd, Resources& resources, VkPipelineBindPoint bindPoint) const
{
  nvvk::WriteSetContainer write{};
  write.append(resources.descriptorBinding[1].getWriteSet(shaderio::BindingPoints::eTlas), resources.sceneRtx.topLevelAS());

  // Normal rendering: output images (ObjectID written to eSelectImage slot as float in .r)
  std::vector<VkDescriptorImageInfo> outputImages = {
      resources.gBuffers.getColorStorageImageInfo(Resources::eImgRendered),   // eResultImage
      resources.gBuffers.getColorStorageImageInfo(Resources::eImgSelection),  // eSelectImage (ObjectID)
  };

#if defined(USE_DLSS)
  if(getEffectiveDlssEnabled(resources))
  {
    using namespace shaderio;
    // Re-route every output image at the path tracer's RR guide-buffer slots. The Dlss adapter
    // hides the inner RenderTarget behind getRrAttachment() so we can iterate the OutputImage enum
    // values without touching m_innerGBuffer directly.
    static constexpr OutputImage kRrSlots[] = {
        eResultImage, eSelectImage, eDlssAlbedo,          eDlssSpecAlbedo, eDlssNormalRoughness,
        eDlssMotion,  eDlssDepth,   eDlssSpecularHitDist, eNrMask,
    };
    outputImages.resize(static_cast<size_t>(kRrSlots[std::size(kRrSlots) - 1]) + 1);
    for(OutputImage slot : kRrSlots)
      outputImages[slot] = m_dlss->getRrAttachment(slot);
  }
#endif

  // The denoiser guide slots (ePtDenoiserGuides) get the images of the denoiser of the accumulation on
  // this frame: OptiX and OIDN are exclusive, and neither shares a frame with DLSS
#if defined(USE_OPTIX_DENOISER)
  if(getEffectiveOptixEnabled(resources))
  {
    using namespace shaderio;
    outputImages.resize(eDenoiserNormal + 1);
    outputImages[eDenoiserAlbedo] = m_optix->getDescriptorImageInfo(OptiXDenoiser::eGBufferAlbedo);
    outputImages[eDenoiserNormal] = m_optix->getDescriptorImageInfo(OptiXDenoiser::eGBufferNormal);
  }
#endif
#if defined(USE_OIDN_DENOISER)
  if(getEffectiveOidnEnabled(resources))
  {
    using namespace shaderio;
    outputImages.resize(eDenoiserNormal + 1);
    outputImages[eDenoiserAlbedo] = m_oidn->getDescriptorImageInfo(OidnDenoiser::eGBufferAlbedo);
    outputImages[eDenoiserNormal] = m_oidn->getDescriptorImageInfo(OidnDenoiser::eGBufferNormal);
  }
#endif


  VkWriteDescriptorSet allTextures = resources.descriptorBinding[1].getWriteSet(shaderio::BindingPoints::eOutImages);
  allTextures.descriptorCount      = uint32_t(outputImages.size());
  write.append(allTextures, outputImages.data());

  // Bind GBuffer depth as storage image for writing hardware depth from path tracer (frame 0)
  // (or the R32_SFLOAT staging image when the depth format cannot be a storage image; see onAttach)
  const VkDescriptorImageInfo depthStorageInfo = m_depthViaStaging ? m_depthStaging.getColorStorageImageInfo(0) :
                                                                     VkDescriptorImageInfo{
                                                                         .imageView = resources.gBuffers.getDepthImageView(),
                                                                         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                                                                     };
  write.append(resources.descriptorBinding[1].getWriteSet(shaderio::BindingPoints::eOutDepth), depthStorageInfo);

  vkCmdPushDescriptorSetKHR(cmd, bindPoint, m_pipelineLayout, 1, write.size(), write.data());
}

//--------------------------------------------------------------------------------------------------
// Create the pipeline
void PathTracer::createPipeline(Resources& resources)
{
  SCOPED_TIMER(__FUNCTION__);
  // Set 3 is the physical sky's scattering LUTs, read by aerial perspective. Always in the layout,
  // even for a scene that never selects that sky: a pipeline layout is built once and the
  // environment changes at runtime, so making the layout depend on it would mean rebuilding the
  // pipeline every time someone switched to an HDR.
  std::vector<VkDescriptorSetLayout> descriptorSetLayouts{resources.descriptorSetLayout[0], resources.descriptorSetLayout[1],
                                                          resources.hdrIbl.getDescriptorSetLayout(),
                                                          resources.skyLutDescriptorSetLayout};

  // Creating the pipeline layout
  VkPushConstantRange        pushConstant{VK_SHADER_STAGE_ALL, 0, sizeof(shaderio::PathtracePushConstant)};
  VkPipelineLayoutCreateInfo plCreateInfo{
      .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount         = uint32_t(descriptorSetLayouts.size()),
      .pSetLayouts            = descriptorSetLayouts.data(),
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstant,
  };
  vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
  NVVK_CHECK(vkCreatePipelineLayout(m_device, &plCreateInfo, nullptr, &m_pipelineLayout));
  NVVK_DBG_NAME(m_pipelineLayout);
}

//--------------------------------------------------------------------------------------------------
// Create the compute pipeline from the live shader module and install it
void PathTracer::createRqPipeline(Resources& /*resources*/)
{
  SCOPED_TIMER(__FUNCTION__);
  // The catcher the live module was compiled for, not the setting: this runs on the compile worker,
  // and ensureShadersAndPipelines has already published the wanted value under the mutex.
  int shadowCatcher       = 0;
  int catcherLightSamples = 1;
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    shadowCatcher       = m_compiled.shadowCatcher;
    catcherLightSamples = m_compiled.catcherLightSamples;
  }
  VkPipeline rqPipeline = buildRqPipeline({.module              = m_shaderModule,
                                           .useSER              = m_useSER,
                                           .dlssTransparency    = currentDlssTransparency(),
                                           .shadowCatcher       = shadowCatcher,
                                           .catcherLightSamples = catcherLightSamples,
                                           .label               = "RQ"});
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    m_rqPipeline = rqPipeline;
    ++m_pipelineGeneration;
  }
}

int PathTracer::currentDlssTransparency() const
{
#if defined(USE_DLSS)
  return static_cast<int>(m_dlss->getTransparencyMode());
#else
  return 0;
#endif
}

//--------------------------------------------------------------------------------------------------
// Build the compute pipeline from `info.module`
VkPipeline PathTracer::buildRqPipeline(const PipelineBuildInfo& info) const
{
  nvvk::Specialization specialization;
  specialization.add(0, info.useSER ? 1 : 0);  // USE_SER
#if defined(USE_DLSS)
  specialization.add(1, int32_t(info.dlssTransparency));  // USE_DLSS_TRANSP
#else
  (void)info.dlssTransparency;
#endif
  specialization.add(2, int32_t(info.shadowCatcher));        // USE_SHADOW_CATCHER
  specialization.add(3, int32_t(info.catcherLightSamples));  // CATCHER_LIGHT_SAMPLES

  VkPipelineShaderStageCreateInfo shaderStage{
      .sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage               = VK_SHADER_STAGE_COMPUTE_BIT,
      .module              = info.module,
      .pName               = info.entry,
      .pSpecializationInfo = specialization.getSpecializationInfo(),
  };

  // Query the driver about pipeline cache hit / compilation duration (core in Vulkan 1.3)
  VkPipelineCreationFeedback           feedback{};
  VkPipelineCreationFeedbackCreateInfo feedbackInfo{
      .sType                     = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
      .pPipelineCreationFeedback = &feedback,
  };

  VkComputePipelineCreateInfo cpCreateInfo{
      .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .pNext  = &feedbackInfo,
      .flags  = m_capturePipelineStats ? VkPipelineCreateFlags(VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR) : 0u,
      .stage  = shaderStage,
      .layout = m_pipelineLayout,
  };

  // NOTE: if the creation is slow, disable the validation layers for faster creation (--vvl 0)
  VkPipeline rqPipeline = VK_NULL_HANDLE;
  NVVK_CHECK(vkCreateComputePipelines(m_device, m_pipelineCache.getCache(), 1, &cpCreateInfo, nullptr, &rqPipeline));
  NVVK_DBG_NAME(rqPipeline);

  const bool valid = (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0;
  const bool hit   = (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) != 0;
  LOGI("%s pipeline creation: %s, %s (%.2f ms)\n", info.label, valid ? "valid" : "invalid",
       hit ? "CACHE HIT" : "cache miss", feedback.duration / 1e6);
  logPipelineStatistics(rqPipeline, info.label);
  return rqPipeline;
}

//--------------------------------------------------------------------------------------------------
// One log line per pipeline executable with the statistics the driver reports for it (register
// count, spills, ...): what decides occupancy, and so the first thing to read after a shader edit
// that should change it. Only when VK_KHR_pipeline_executable_properties is enabled, which also
// makes the pipelines capture them (VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR). NVIDIA's driver
// reports the ray-query (compute) pipeline but no executables for the ray tracing pipeline.
void PathTracer::logPipelineStatistics(VkPipeline pipeline, const char* label) const
{
  if(!m_capturePipelineStats)
    return;
  const VkPipelineInfoKHR pipelineInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipeline};
  uint32_t                executableCount = 0;
  vkGetPipelineExecutablePropertiesKHR(m_device, &pipelineInfo, &executableCount, nullptr);
  std::vector<VkPipelineExecutablePropertiesKHR> executables(executableCount, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
  vkGetPipelineExecutablePropertiesKHR(m_device, &pipelineInfo, &executableCount, executables.data());
  for(uint32_t i = 0; i < executableCount; ++i)
  {
    const VkPipelineExecutableInfoKHR executableInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipeline, .executableIndex = i};
    uint32_t statCount = 0;
    vkGetPipelineExecutableStatisticsKHR(m_device, &executableInfo, &statCount, nullptr);
    std::vector<VkPipelineExecutableStatisticKHR> stats(statCount, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
    vkGetPipelineExecutableStatisticsKHR(m_device, &executableInfo, &statCount, stats.data());
    std::string line;
    for(size_t s = 0; s < stats.size(); s++)
    {
      const VkPipelineExecutableStatisticKHR& stat = stats[s];
      line += fmt::format("{}{}=", line.empty() ? "" : ", ", stat.name);
      switch(stat.format)
      {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
          line += stat.value.b32 ? "true" : "false";
          break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
          line += std::to_string(stat.value.i64);
          break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
          line += std::to_string(stat.value.u64);
          break;
        default:
          line += fmt::format("{:.3g}", stat.value.f64);
          break;
      }
    }
    LOGI("%s pipeline executable %u (%s): %s\n", label, i, executables[i].name, line.c_str());
  }
}


//--------------------------------------------------------------------------------------------------
// Create the RTX pipeline and its SBT from the live shader module and install them
void PathTracer::createRtxPipeline(Resources& resources)
{
  SCOPED_TIMER(__FUNCTION__);
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    vkDestroyPipeline(m_device, m_rtxPipeline, nullptr);
    m_rtxPipeline = VK_NULL_HANDLE;
  }

  int shadowCatcher       = 0;  // as in createRqPipeline: the live module's value, read under the mutex
  int catcherLightSamples = 1;
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    shadowCatcher       = m_compiled.shadowCatcher;
    catcherLightSamples = m_compiled.catcherLightSamples;
  }
  const RtxBuild build = buildRtxPipeline(resources, {.module              = m_shaderModule,
                                                      .useSER              = m_useSER,
                                                      .dlssTransparency    = currentDlssTransparency(),
                                                      .shadowCatcher       = shadowCatcher,
                                                      .catcherLightSamples = catcherLightSamples,
                                                      .label               = "RTX"});

  std::lock_guard<std::mutex> lock(m_compileMutex);
  resources.allocator.destroyBuffer(m_sbtBuffer);
  m_rtxPipeline = build.pipeline;
  m_sbtBuffer   = build.sbtBuffer;
  m_sbtRegions  = build.sbtRegions;
  ++m_pipelineGeneration;
}

//--------------------------------------------------------------------------------------------------
// Build the RTX pipeline from `info.module`, and the SBT that goes with it
PathTracer::RtxBuild PathTracer::buildRtxPipeline(Resources& resources, const PipelineBuildInfo& info) const
{
  // Creating all shaders
  enum ShaderStages
  {
    eRaygen,
    eMiss,
    eShadowMiss,
    eClosestHit,
    eShadowClosestHit,
    eAnyHit,
    eShadowAnyHit,
    eShaderGroupCount
  };

  // RTX Pipeline
  std::array<VkPipelineShaderStageCreateInfo, 7> stages{};
  for(auto& stage : stages)
  {
    stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.module = info.module;
  }
  stages[eRaygen].pName = "rgenMain";
  stages[eRaygen].stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;

  stages[eMiss].pName = "rmissMain";
  stages[eMiss].stage = VK_SHADER_STAGE_MISS_BIT_KHR;

  stages[eClosestHit].pName = "rchitMain";
  stages[eClosestHit].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;

  stages[eAnyHit].pName = "rahitMain";
  stages[eAnyHit].stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;

  //Shadow
  stages[eShadowMiss].pName = "rmissShadow";
  stages[eShadowMiss].stage = VK_SHADER_STAGE_MISS_BIT_KHR;

  stages[eShadowClosestHit].pName = "rchitShadow";
  stages[eShadowClosestHit].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;

  stages[eShadowAnyHit].pName = "rahitShadow";
  stages[eShadowAnyHit].stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;

  // Shader groups
  VkRayTracingShaderGroupCreateInfoKHR group{
      .sType              = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .generalShader      = VK_SHADER_UNUSED_KHR,
      .closestHitShader   = VK_SHADER_UNUSED_KHR,
      .anyHitShader       = VK_SHADER_UNUSED_KHR,
      .intersectionShader = VK_SHADER_UNUSED_KHR,
  };

  std::vector<VkRayTracingShaderGroupCreateInfoKHR> shader_groups;
  // Raygen
  group.type          = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
  group.generalShader = eRaygen;
  shader_groups.push_back(group);

  // Miss-0
  group.type          = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
  group.generalShader = eMiss;
  shader_groups.push_back(group);

  // Shadow Miss-1
  group.type          = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
  group.generalShader = eShadowMiss;
  shader_groups.push_back(group);

  // Hit Group-0
  group.type             = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
  group.generalShader    = VK_SHADER_UNUSED_KHR;
  group.closestHitShader = eClosestHit;
  group.anyHitShader     = eAnyHit;
  shader_groups.push_back(group);

  // Hit Group-1
  group.type             = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
  group.generalShader    = VK_SHADER_UNUSED_KHR;
  group.closestHitShader = eShadowClosestHit;
  group.anyHitShader     = eShadowAnyHit;
  shader_groups.push_back(group);

  // Shader Execution Reorder (SER)
  nvvk::Specialization specialization;
  specialization.add(0, info.useSER ? 1 : 0);  // USE_SER
#if defined(USE_DLSS)
  specialization.add(1, int32_t(info.dlssTransparency));  // USE_DLSS_TRANSP
#else
  (void)info.dlssTransparency;
#endif
  specialization.add(2, int32_t(info.shadowCatcher));        // USE_SHADOW_CATCHER
  specialization.add(3, int32_t(info.catcherLightSamples));  // CATCHER_LIGHT_SAMPLES
  stages[eRaygen].pSpecializationInfo = specialization.getSpecializationInfo();


  // Query the driver about pipeline cache hit / compilation duration (core in Vulkan 1.3)
  VkPipelineCreationFeedback           feedback{};
  VkPipelineCreationFeedbackCreateInfo feedbackInfo{
      .sType                     = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
      .pPipelineCreationFeedback = &feedback,
  };

  // Allow the pipeline to use opacity micromaps (EXT_mesh_opacity_micromap); harmless when
  // geometry is not carrying a micromap. Only set when the device supports VK_KHR_opacity_micromap.
  VkPipelineCreateFlags flags = resources.settings.opacityMicromapSupported ?
                                    VkPipelineCreateFlags(VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_KHR) :
                                    VkPipelineCreateFlags(0);
  if(m_capturePipelineStats)
    flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;

  // Assemble the shader stages and recursion depth info into the ray tracing pipeline
  VkRayTracingPipelineCreateInfoKHR rtPipelineCreateInfo{
      .sType                        = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .pNext                        = &feedbackInfo,
      .flags                        = flags,
      .stageCount                   = static_cast<uint32_t>(stages.size()),  // Stages are shaders
      .pStages                      = stages.data(),
      .groupCount                   = static_cast<uint32_t>(shader_groups.size()),
      .pGroups                      = shader_groups.data(),
      .maxPipelineRayRecursionDepth = 2,  // Ray depth
      .layout                       = m_pipelineLayout,
  };

  // Time the create (+ join, when deferred) wall-clock ourselves. The NVIDIA driver does
  // not populate VkPipelineCreationFeedback when a VkDeferredOperationKHR is used, so
  // feedback.duration and the VALID_BIT cannot be relied on on the deferred path.
  // NOTE: if the creation is slow, disable the validation layers for faster creation (--vvl 0)
  const auto createStart = std::chrono::steady_clock::now();
  VkPipeline rtxPipeline = VK_NULL_HANDLE;

#if USE_DEFERRED_RTX_COMPILE
  // Deferred host operation: lets the driver split the SPIR-V->ISA compile across worker
  // threads. On a cache hit the call returns VK_SUCCESS immediately and the join loop is a
  // no-op, so this is safe to do unconditionally.
  VkDeferredOperationKHR deferredOp = VK_NULL_HANDLE;
  NVVK_CHECK(vkCreateDeferredOperationKHR(m_device, nullptr, &deferredOp));

  VkResult createResult = vkCreateRayTracingPipelinesKHR(m_device, deferredOp, m_pipelineCache.getCache(), 1,
                                                         &rtPipelineCreateInfo, nullptr, &rtxPipeline);

  if(createResult == VK_OPERATION_DEFERRED_KHR)
  {
    // Parallelize the compile across worker threads. We spawn (maxConcurrency - 1) workers
    // and have the calling thread also participate, so we use all available parallelism
    // reported by the driver without over-subscribing.
    const uint32_t maxConcurrency = vkGetDeferredOperationMaxConcurrencyKHR(m_device, deferredOp);
    const uint32_t hwConcurrency  = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t threadCount    = std::min(maxConcurrency, hwConcurrency);

    auto joinLoop = [this, deferredOp]() {
      VkResult r;
      do
      {
        r = vkDeferredOperationJoinKHR(m_device, deferredOp);
      } while(r == VK_THREAD_IDLE_KHR);
      // VK_THREAD_DONE_KHR: no more work available for this thread (others may still be running)
      // VK_SUCCESS: whole deferred op finished
    };

    std::vector<std::thread> workers;
    workers.reserve(threadCount > 0 ? threadCount - 1 : 0);
    for(uint32_t i = 1; i < threadCount; ++i)
      workers.push_back(std::thread(joinLoop));
    joinLoop();
    for(auto& t : workers)
      t.join();

    // All threads returned either VK_THREAD_DONE_KHR or VK_SUCCESS; poll the final result
    // (per spec, VK_NOT_READY means workers are done but some bookkeeping remains).
    VkResult finalResult;
    do
    {
      finalResult = vkGetDeferredOperationResultKHR(m_device, deferredOp);
    } while(finalResult == VK_NOT_READY);
    NVVK_CHECK(finalResult);
  }
  else
  {
    NVVK_CHECK(createResult);
  }

  vkDestroyDeferredOperationKHR(m_device, deferredOp, nullptr);
  const bool wasDeferred = (createResult == VK_OPERATION_DEFERRED_KHR);
#else
  // Synchronous path: no deferred op, driver is expected to populate VkPipelineCreationFeedback.
  NVVK_CHECK(vkCreateRayTracingPipelinesKHR(m_device, VK_NULL_HANDLE, m_pipelineCache.getCache(), 1,
                                            &rtPipelineCreateInfo, nullptr, &rtxPipeline));
  const bool wasDeferred = false;
#endif

  NVVK_DBG_NAME(rtxPipeline);

  const double elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - createStart).count();

  // Log pipeline creation status and whether deferred compilation was used. On the deferred
  // path the driver may skip filling in VkPipelineCreationFeedback, so we rely on our own
  // wall-clock timing and treat the cache-hit bit as a best-effort hint.
  const bool  valid = (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) != 0;
  const char* cacheStatus =
      valid ? ((feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) ? "CACHE HIT" : "cache miss") :
              "cache status unknown";
  LOGI("%s pipeline creation: %s, deferred=%s (%.2f ms)\n", info.label, cacheStatus, wasDeferred ? "yes" : "no", elapsedMs);
  logPipelineStatistics(rtxPipeline, info.label);

  // Create the Shading Binding Table
  {
    // Shader Binding Table (SBT) setup
    nvvk::SBTGenerator sbtGenerator;
    sbtGenerator.init(m_device, m_rtPipelineProperties);

    // Prepare SBT data from ray pipeline
    size_t bufferSize = sbtGenerator.calculateSBTBufferSize(rtxPipeline, rtPipelineCreateInfo);

    // Create SBT buffer using the size from above
    nvvk::Buffer sbtBuffer;
    NVVK_CHECK(resources.allocator.createBuffer(
        sbtBuffer, bufferSize, VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT, sbtGenerator.getBufferAlignment()));
    NVVK_DBG_NAME(sbtBuffer.buffer);

    // Pass the manual mapped pointer to fill the SBT data
    NVVK_CHECK(sbtGenerator.populateSBTBuffer(sbtBuffer.address, bufferSize, sbtBuffer.mapping));

    // Retrieve the regions, which are using addresses based on the m_sbtBuffer.address
    nvvk::SBTGenerator::Regions sbtRegions = sbtGenerator.getSBTRegions();

    sbtGenerator.deinit();

    return {rtxPipeline, sbtBuffer, sbtRegions};
  }
}


//--------------------------------------------------------------------------------------------------
// Compile the shader
bool PathTracer::reloadShader(Resources& resources)
{
  if(m_compileThread.joinable())
    m_compileThread.join();

  // SYNC NOTE: User-initiated shader reload — cached pipelines may still be in flight from a
  // recent variant switch; live handles are destroyed in compileShader() below.
  NVVK_CHECK(vkQueueWaitIdle(resources.app->getQueue(0).queue));
  destroyVariantCache(resources);
  m_prefetchFailed.clear();  // the source may be fixed now
  m_skipVariantCache      = true;
  const bool compiledFile = compileShader(resources, true);
  m_skipVariantCache      = false;
  return compiledFile;
}

//--------------------------------------------------------------------------------------------------
// Compile the shader
bool PathTracer::compileShader(Resources& resources, bool fromFile)
{
  SCOPED_TIMER(__FUNCTION__);
  // Variant cache: try to find a previously-compiled shader + pipelines for the variant the
  // user wants this frame. On hit we skip both the Slang recompile and the RT pipeline link
  // (the slow part - the driver can take several seconds per RTX pipeline). On miss we
  // proceed with the normal compile path and the new entry will be stored on the next
  // variant switch.
  // The key is read once: it depends on the frame (see makeVariantKey()), and the macros below and
  // m_compiled must describe the same variant.
  const VariantKey key = makeVariantKey(resources);
  if(fromFile && !m_skipVariantCache)
  {
    if(swapVariant(resources, key))
    {
      LOGI("[PathTracer] Variant cache hit.\n");
      return true;
    }
    // Cache miss: handles were cleared; will rebuild below.
  }

  VkPushConstantRange pushConstant{VK_SHADER_STAGE_ALL, 0, sizeof(shaderio::PathtracePushConstant)};

  // Set 3 is the physical sky's scattering LUTs, read by aerial perspective. Always in the layout,
  // even for a scene that never selects that sky: a pipeline layout is built once and the
  // environment changes at runtime, so making the layout depend on it would mean rebuilding the
  // pipeline every time someone switched to an HDR.
  std::vector<VkDescriptorSetLayout> descriptorSetLayouts{resources.descriptorSetLayout[0], resources.descriptorSetLayout[1],
                                                          resources.hdrIbl.getDescriptorSetLayout(),
                                                          resources.skyLutDescriptorSetLayout};

  VkShaderCreateInfoEXT shaderInfo{
      .sType                  = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage                  = VK_SHADER_STAGE_COMPUTE_BIT,
      .codeType               = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize               = gltf_pathtrace_slang_sizeInBytes,
      .pCode                  = gltf_pathtrace_slang,
      .pName                  = "computeMain",
      .setLayoutCount         = uint32_t(descriptorSetLayouts.size()),
      .pSetLayouts            = descriptorSetLayouts.data(),
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstant,
  };

  // Compile from shader file if requested, used when reloading the shader
  bool                  compiledFromFile = false;
  std::vector<uint32_t> fileSpirv;  // shaderInfo points into it until the module is created below
  if(fromFile)
  {
    SCOPED_TIMER("Slang compile from file");
    if(compileSpirv(resources, key, fileSpirv))
    {
      shaderInfo.codeSize = fileSpirv.size() * sizeof(uint32_t);
      shaderInfo.pCode    = fileSpirv.data();
      compiledFromFile    = true;
    }
    else
    {
      // Falls back to the embedded SPIR-V, which is built with USE_OMM=0: in a scene with
      // micromaps its ray queries lack the OpacityMicromapIdKHR opt-in until a compile succeeds.
      LOGW("Error compiling gltf_pathtrace.slang\n");
    }
  }

  // Create a shader module
  {
    SCOPED_TIMER("Create Shader Module");
    forgetCausticPipelines(m_shaderModule);
    vkDestroyShaderModule(m_device, m_shaderModule, nullptr);
    m_shaderModule = createShaderModule(shaderInfo.pCode, shaderInfo.codeSize);
  }

  // Record which variant this compile is, so getPendingCompileWork() can tell whether the settings
  // still match it. A from-file compile follows the live settings. The embedded SPIR-V mirrors the
  // CMake build (see CMakeLists.txt): the universal build (not optimal, all-on features, the guide gates
  // the build supports compiled in), which is the default VariantKey. It needs no Slang compile, and
  // its SPIR-V is the same bytes every run, so its pipeline comes out of the pipeline cache.
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    if(compiledFromFile)
      m_compiled = key;
    else
      m_compiled = VariantKey{};

    // Destroy pipeline since there is a new shader
    destroyPipelinesLocked();
  }

  return !fromFile || compiledFromFile;
}

//--------------------------------------------------------------------------------------------------
// Compile gltf_pathtrace.slang as `key`, into resources.slangCompiler. The shader macros come from the
// key, so a variant other than the live one (the sibling prefetch) compiles the same way.
bool PathTracer::compileSpirv(Resources& resources, const VariantKey& key, std::vector<uint32_t>& spirv)
{
  std::vector<std::pair<std::string, std::string>> macros = {
      {"AVAILABLE_SER", std::to_string(m_supportSER)},
      {"WIREFRAME", std::to_string(key.wireframe ? 1 : 0)},
      // Debug-only visualization (incl. the OMM debug payload field). Compiled out of the normal
      // render path so it adds no payload/register cost; a mode switch triggers a recompile.
      {"USE_VISUALIZE", std::to_string(key.visualize ? 1 : 0)},
      // Ray queries against a BLAS with an opacity micromap need an explicit opt-in (see gltf_pathtrace.slang).
      {"USE_OMM", std::to_string(key.omm ? 1 : 0)},
      // Beta caustics: the photon pass and the paths' side of the partition (caustics.h.slang)
      {"USE_CAUSTICS", std::to_string(key.caustics ? 1 : 0)},
  };
  // Not optimal = the universal build: one shader for every denoiser state (see makeVariantKey())
  nvvkgltf::appendPathTracerDlssShaderMacro(macros, key.dlssGuide, key.dlss, /*universal=*/!key.optimal);

  // Scene-aware optimal mode: set every GLTF_USE_* to 0 or 1 from SceneFeatureSet.
  // Never pass MAT_EXT_X=0 (that would change GltfShadeMaterial layout while the host
  // uploads the all-on struct).
  if(key.optimal)
  {
    nvvkgltf::appendPathTracerOptimalMacros(macros, key.features);

    LOGI(
        "[PathTracer] Optimal shader: scene uses [%s]; %d GLTF_USE_* gates off "
        "(each set explicitly to 0 or 1).\n",
        key.features.toString().c_str(), key.features.unusedExtensionCount());
  }

  // Same variant, same sources, same Slang: the SPIR-V is already on disk
  std::string variantText = "gltf_pathtrace.slang";
  for(const auto& [k, v] : macros)
    variantText += fmt::format("|{}={}", k, v);
#if defined(USE_DLSS)
  variantText += "|HAS_DLSS_MOTION=1";  // applyCommonShaderMacros()
#endif
  VkPhysicalDeviceProperties gpuProps{};
  vkGetPhysicalDeviceProperties(resources.allocator.getPhysicalDevice(), &gpuProps);
  const std::string cacheKey = spirvcache::makeKey(nvsamples::getShaderDirs(), variantText, gpuProps.vendorID);
  if(spirvcache::load(cacheKey, spirv))
  {
    LOGI("[PathTracer] SPIR-V cache hit (%s)\n", cacheKey.c_str());
    return true;
  }

  resources.slangCompiler.clearMacros();
  nvvkgltf::applyCommonShaderMacros(resources.slangCompiler);
  for(const auto& [k, v] : macros)
    resources.slangCompiler.addMacro({k.c_str(), v.c_str()});

  if(!resources.slangCompiler.compileFile("gltf_pathtrace.slang"))
    return false;
  const uint32_t* code = resources.slangCompiler.getSpirv();
  spirv.assign(code, code + resources.slangCompiler.getSpirvSize() / sizeof(uint32_t));
  spirvcache::store(cacheKey, spirv);
  return true;
}

VkShaderModule PathTracer::createShaderModule(const void* code, size_t codeSize) const
{
  VkShaderModuleCreateInfo moduleInfo{
      .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = codeSize,
      .pCode    = static_cast<const uint32_t*>(code),
  };
  VkShaderModule module = VK_NULL_HANDLE;
  NVVK_CHECK(vkCreateShaderModule(m_device, &moduleInfo, nullptr, &module));
  NVVK_DBG_NAME(module);
  return module;
}

//--------------------------------------------------------------------------------------------------
// The variant the current settings ask for -- the variant-cache key compileShader() looks up.
// DLSS's guide captures cost every sample, so they are compiled in only for the frames DLSS renders:
// with OptiX or OIDN also on, frame 0, while the frames after it run the regular variant. Each camera
// start and stop is then a cached-variant swap in prepareFrame(); a moving camera stays on DLSS's.
// While DLSS is still loading, its variant is compiled ahead of its first frame.
PathTracer::VariantKey PathTracer::makeVariantKey(const Resources& resources) const
{
  VariantKey key = wantedVariantKey(resources);
  if(key.optimal && m_optimalFallback)  // see updateOptimalFallback()
  {
    // The universal build: always at hand, whatever DLSS, OptiX, OIDN and the scene's materials ask
    // for, so none of them waits on a compile. Caustics are the exception: they are a feature of
    // their own rather than a state of the denoisers, and engage when their variant is ready (unless
    // that build failed, then they get a universal build of their own, as before).
    key.optimal   = false;
    key.features  = {};
    key.dlss      = false;
    key.dlssGuide = false;
    key.caustics  = key.caustics && m_optimalFailed;
  }
  return key;
}

PathTracer::VariantKey PathTracer::wantedVariantKey(const Resources& resources) const
{
  const bool optimal = resources.settings.optimalShader;
  return VariantKey{
      resources.settings.wireframe,
      resources.settings.activeVisualization() != shaderio::Visualization::eRendered,
      wantOpacityMicromapShader(resources),
      optimal,
      // The universal build serves every denoiser state, so only an optimal key follows them
      optimal && isDlssEnabled() && (!isAccumulationDenoiserEnabled() || m_dlssPhase),
      optimal && resources.currentFeatureSet.has(nvvkgltf::SceneFeatureSet::eDlssGuide),
      m_supportRayQuery && m_caustics.enabled(),  // The photon pass is a compute pipeline of this module
      resources.settings.optimalShader ? resources.currentFeatureSet : nvvkgltf::SceneFeatureSet{},
#if defined(USE_DLSS)
      m_dlss ? static_cast<int>(m_dlss->getTransparencyMode()) : 0,
#else
      0,
#endif
      currentShadowCatcher(resources),
      currentCatcherLightSamples(resources),
  };
}

//--------------------------------------------------------------------------------------------------
// The shadow catcher is a pipeline specialization constant: the path tracer carries no per-pixel
// catcher state, and allocates no buffer for it, unless the infinite plane is one. Three states,
// so that a catcher without reflections keeps the extra ray out of the compiled shader entirely:
// 0 = no catcher, 1 = the shadow alone, 2 = the shadow and the ground's reflection.
int PathTracer::currentShadowCatcher(const Resources& resources)
{
  if(!resources.settings.useInfinitePlane || !resources.settings.isShadowCatcher)
    return 0;
  return resources.settings.catcherReflection ? 2 : 1;
}

//--------------------------------------------------------------------------------------------------
// The catcher's ratio needs a few paired light samples before it means anything: one makes it 0 or
// 1 and nothing between, which composes as a black speck on an opaque matte. An accumulated render
// gets them from its own samples. A frame DLSS renders traces a single path per pixel and starts
// over every frame, so there the catcher hit pairs several, and only there: a second shadow ray in
// the compiled shader costs the whole launch about a tenth of its throughput whether it runs or
// not, which is why this is a specialization constant and not a loop bound from the push constant.
static constexpr int kCatcherLightSamplesDlss = 4;

int PathTracer::currentCatcherLightSamples(const Resources& resources) const
{
  if(currentShadowCatcher(resources) == 0)
    return 1;
  return isDlssEnabled() ? kCatcherLightSamplesDlss : 1;
}

//--------------------------------------------------------------------------------------------------
// One ShadowCatcherPixel per pixel of the traced region. Nothing clears it: the first frame after
// any reset replaces every entry instead of weighting it (processPixel's replaceAccum), which is
// the same rule the result image follows. The buffer only grows, so a render size that comes back
// -- DLSS and an accumulated render alternate in some modes -- reuses it.
VkDeviceAddress PathTracer::updateShadowCatcherBuffer(Resources& resources, VkExtent2D renderSize)
{
  if(currentShadowCatcher(resources) == 0)
  {
    if(m_shadowCatcherBuffer.buffer != VK_NULL_HANDLE)
    {
      // The frames in flight may still read it, so the application frees it behind them.
      nvvk::ResourceAllocator* allocator = &resources.allocator;
      nvvk::Buffer             retired   = m_shadowCatcherBuffer;
      resources.app->submitResourceFree([allocator, retired]() mutable { allocator->destroyBuffer(retired); });
      m_shadowCatcherBuffer = {};
    }
    return 0;
  }

  const VkDeviceSize bytes = VkDeviceSize(renderSize.width) * renderSize.height * sizeof(shaderio::ShadowCatcherPixel);
  if(m_shadowCatcherBuffer.buffer == VK_NULL_HANDLE || m_shadowCatcherBuffer.bufferSize < bytes)
  {
    if(m_shadowCatcherBuffer.buffer != VK_NULL_HANDLE)
    {
      NVVK_CHECK(vkDeviceWaitIdle(resources.allocator.getDevice()));  // the frames in flight read the old one
      resources.allocator.destroyBuffer(m_shadowCatcherBuffer);
    }
    NVVK_CHECK(resources.allocator.createBuffer(
        m_shadowCatcherBuffer, bytes, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
    NVVK_DBG_NAME(m_shadowCatcherBuffer.buffer);
  }
  return m_shadowCatcherBuffer.address;
}

std::string PathTracer::VariantKey::shaderDiff(const VariantKey& to) const
{
  std::string diff;
  auto        add = [&](const char* name, bool a, bool b) {
    if(a != b)
      diff += std::string(diff.empty() ? "" : ", ") + name + (a ? " 1->0" : " 0->1");
  };
  add("wireframe", wireframe, to.wireframe);
  add("visualize", visualize, to.visualize);
  add("omm", omm, to.omm);
  add("optimal", optimal, to.optimal);
  add("dlss", dlss, to.dlss);
  add("dlssGuide", dlssGuide, to.dlssGuide);
  add("caustics", caustics, to.caustics);
  if(optimal && to.optimal && features != to.features)
    diff += std::string(diff.empty() ? "" : ", ") + "features [" + features.toString() + "] -> [" + to.features.toString() + "]";
  return diff.empty() ? "no shader field changed" : diff;
}

//--------------------------------------------------------------------------------------------------
// Swap in the wanted variant if the cache already holds it. A hit is only a handle swap, so
// onRender() does it inline instead of going through the async worker and the BusyWindow, whose
// completion resets the accumulation. On a miss nothing is touched: the live handles stay put for
// compileShader() to park.
bool PathTracer::tryRestoreCachedVariant(Resources& resources)
{
  if(m_skipVariantCache)
    return false;
  const VariantKey key = makeVariantKey(resources);
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    if(std::none_of(m_variantCache.begin(), m_variantCache.end(),
                    [&](const VariantCacheEntry& e) { return e.key == key; }))
      return false;
  }
  const bool hit = swapVariant(resources, key);
  if(hit)  // debug level: with DLSS-RR and OptiX or OIDN, every camera start and stop swaps
    LOGD("[PathTracer] Variant cache hit (swapped in place).\n");
  return hit;
}

void PathTracer::destroyPipelinesLocked()
{
  vkDestroyPipeline(m_device, m_rtxPipeline, nullptr);
  m_rtxPipeline = VK_NULL_HANDLE;
  vkDestroyPipeline(m_device, m_rqPipeline, nullptr);
  m_rqPipeline = VK_NULL_HANDLE;
}

//--------------------------------------------------------------------------------------------------
// Variant cache: park the active shader+pipelines+SBT under the variant they were built for, and
// try to restore handles for a target variant. Returns true on cache hit (caller can skip the
// expensive Slang recompile + RT pipeline link + SBT build).
//
// Reasoning for moving handles rather than copying: VkPipeline / VkShaderModule / nvvk::Buffer
// are not reference-counted across copies. We always have exactly one "live" instance per
// variant; the cache holds the others. On cache hit the current active handles are swapped with
// the cached ones (active handles for the OLD variant get parked, NEW handles become active).
//
// The SBT belongs to the RTX pipeline that built it (shader group handles are pipeline-specific)
// so we have to swap them together. Forgetting to swap the SBT causes a crash on the first
// dispatched ray because traversal jumps to handles from a different pipeline.
bool PathTracer::swapVariant(Resources& resources, const VariantKey& newKey)
{
  std::lock_guard<std::mutex> lock(m_compileMutex);

  // 1) Park the currently-active shader/pipelines/SBT so we don't leak them.
  const VariantKey currentKey = m_compiled;
  const bool       hasLive    = m_shaderModule != VK_NULL_HANDLE || m_rtxPipeline != VK_NULL_HANDLE
                       || m_rqPipeline != VK_NULL_HANDLE || m_sbtBuffer.buffer != VK_NULL_HANDLE;
  if(hasLive)
  {
    // If the current variant already exists in the cache (possible after a switch that
    // happened without our knowledge), update it in place rather than duplicating.
    bool foundExisting = false;
    for(auto& e : m_variantCache)
    {
      if(e.key == currentKey)
      {
        // Reclaim any stale handles already cached for this key before overwriting.
        if(e.shaderModule != VK_NULL_HANDLE && e.shaderModule != m_shaderModule)
        {
          forgetCausticPipelines(e.shaderModule);
          vkDestroyShaderModule(m_device, e.shaderModule, nullptr);
        }
        if(e.rtxPipeline != VK_NULL_HANDLE && e.rtxPipeline != m_rtxPipeline)
          vkDestroyPipeline(m_device, e.rtxPipeline, nullptr);
        if(e.rqPipeline != VK_NULL_HANDLE && e.rqPipeline != m_rqPipeline)
          vkDestroyPipeline(m_device, e.rqPipeline, nullptr);
        if(e.sbtBuffer.buffer != VK_NULL_HANDLE && e.sbtBuffer.buffer != m_sbtBuffer.buffer)
          resources.allocator.destroyBuffer(e.sbtBuffer);
        e.shaderModule = m_shaderModule;
        e.rtxPipeline  = m_rtxPipeline;
        e.rqPipeline   = m_rqPipeline;
        e.useSER       = m_pipelineUseSER;
        e.sbtBuffer    = m_sbtBuffer;
        e.sbtRegions   = m_sbtRegions;
        foundExisting  = true;
        break;
      }
    }
    if(!foundExisting)
    {
      // Front is most-recently used, so the LRU trim below evicts from the back.
      m_variantCache.insert(m_variantCache.begin(), VariantCacheEntry{currentKey, m_shaderModule, m_rtxPipeline, m_rqPipeline,
                                                                      m_pipelineUseSER, m_sbtBuffer, m_sbtRegions});
    }
  }

  // Detach handles from the live slots; if we find a hit we'll fill them from cache,
  // otherwise the caller will rebuild fresh.
  m_shaderModule = VK_NULL_HANDLE;
  m_rtxPipeline  = VK_NULL_HANDLE;
  m_rqPipeline   = VK_NULL_HANDLE;
  m_sbtBuffer    = {};
  m_sbtRegions   = {};

  // 2) Look up newKey. On hit, lift its handles out of the cache slot (so we don't
  // hold duplicate ownership) and remove the slot from the cache.
  for(auto it = m_variantCache.begin(); it != m_variantCache.end(); ++it)
  {
    if(it->key == newKey)
    {
      m_shaderModule = it->shaderModule;  // SER does not affect the SPIR-V, so this is always reusable
      if(it->useSER == m_pipelineUseSER)
      {
        m_rtxPipeline = it->rtxPipeline;
        m_rqPipeline  = it->rqPipeline;
        m_sbtBuffer   = it->sbtBuffer;
        m_sbtRegions  = it->sbtRegions;
        ++m_pipelineGeneration;
      }
      else
      {
        // Cached with the other SER setting: discard the pipelines (and the SBT built from the RTX
        // one) and let ensureShadersAndPipelines() rebuild them at the current setting.
        vkDestroyPipeline(m_device, it->rtxPipeline, nullptr);
        vkDestroyPipeline(m_device, it->rqPipeline, nullptr);
        resources.allocator.destroyBuffer(it->sbtBuffer);
        m_rtxPipeline = VK_NULL_HANDLE;
        m_rqPipeline  = VK_NULL_HANDLE;
        m_sbtBuffer   = {};
        m_sbtRegions  = {};
      }
      m_compiled = newKey;
      m_variantCache.erase(it);
      return true;
    }
  }

  // 3) Enforce LRU bound: drop oldest entries if over capacity.
  while(m_variantCache.size() > kVariantCacheMaxEntries)
  {
    // The oldest that is not pinned (see isPinnedVariant())
    size_t victim = m_variantCache.size();
    for(size_t i = m_variantCache.size(); i-- > 0;)
    {
      if(!isPinnedVariant(m_variantCache[i].key))
      {
        victim = i;
        break;
      }
    }
    if(victim == m_variantCache.size())
      break;
    destroyCacheEntry(resources, m_variantCache[victim]);
    m_variantCache.erase(m_variantCache.begin() + static_cast<ptrdiff_t>(victim));
  }

  return false;  // miss: caller must (re)compile + (re)build pipelines + (re)build SBT
}

// The caustic pipelines of a module that is about to be destroyed (its handle may be handed out again)
void PathTracer::forgetCausticPipelines(VkShaderModule module)
{
  if(module == VK_NULL_HANDLE)
    return;
  for(size_t i = 0; i < m_causticPipelines.size();)
  {
    if(m_causticPipelines[i].module == module)
    {
      vkDestroyPipeline(m_device, m_causticPipelines[i].pipeline, nullptr);
      m_causticPipelines.erase(m_causticPipelines.begin() + i);
    }
    else
      ++i;
  }
}

void PathTracer::destroyCacheEntry(Resources& resources, VariantCacheEntry& entry)
{
  forgetCausticPipelines(entry.shaderModule);
  vkDestroyShaderModule(m_device, entry.shaderModule, nullptr);
  vkDestroyPipeline(m_device, entry.rtxPipeline, nullptr);
  vkDestroyPipeline(m_device, entry.rqPipeline, nullptr);
  resources.allocator.destroyBuffer(entry.sbtBuffer);
  entry = {};
}

//--------------------------------------------------------------------------------------------------
// Destroy every cached variant (called from onDetach). Live handles are NOT touched here -
// onDetach's explicit vkDestroyPipeline / vkDestroyShaderModule cover the active slots; the active SBT
// is freed in onDetach via resources.allocator.destroyBuffer(m_sbtBuffer).
void PathTracer::destroyVariantCache(Resources& resources)
{
  finishPrefetch(resources);
  for(auto& e : m_variantCache)
    destroyCacheEntry(resources, e);
  m_variantCache.clear();
}

//--------------------------------------------------------------------------------------------------
// The variant the frames after this one switch to with no settings change. With DLSS-RR and OptiX or
// OIDN both on, frame 0 renders DLSS's variant and the frames after it the regular one (see
// makeVariantKey()), so whichever of the two is built, the other is needed a frame later.
std::optional<PathTracer::VariantKey> PathTracer::siblingVariant(const VariantKey& key) const
{
  if(!key.optimal || !isDlssEnabled() || !isAccumulationDenoiserEnabled())
    return std::nullopt;  // the universal build serves both frames
  VariantKey sibling = key;
  sibling.dlss       = !key.dlss;
  return sibling;
}

//--------------------------------------------------------------------------------------------------
// Start building the live variant's sibling (siblingVariant()) in the background. Called on the
// compile worker right before the live pipeline builds, so the two build at the same time.
void PathTracer::prefetchSiblingVariant(Resources& resources)
{
  finishPrefetch(resources);

  VariantKey compiled;
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    compiled = m_compiled;
  }
  if(const std::optional<VariantKey> sibling = siblingVariant(compiled))
  {
    LOGI("[PathTracer] Prefetching the sibling variant (%s)\n", compiled.shaderDiff(*sibling).c_str());
    startPrefetch(resources, {*sibling});
  }
}

//--------------------------------------------------------------------------------------------------
// Build `keys` on a background thread: the Slang compile of each variant the cache has no module
// for, one after the other, then their pipelines for the current technique, each on its own thread.
// Their cache entries, if any, leave the cache until finishPrefetch() puts them back, so the render
// thread never swaps in, or evicts, a module the prefetch is using. No other prefetch may be running.
void PathTracer::startPrefetch(Resources& resources, const std::vector<VariantKey>& keys)
{
  std::lock_guard<std::mutex> prefetchLock(m_prefetchMutex);
  assert(!m_prefetchThread.joinable());

  const RenderTechnique          technique = m_renderTechnique;
  const bool                     useSER    = m_useSER;
  std::vector<VariantCacheEntry> entries;
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    for(const VariantKey& key : keys)
    {
      VariantCacheEntry entry{.key = key};
      bool              built = false;
      for(size_t i = 0; i < m_variantCache.size(); ++i)
      {
        VariantCacheEntry& cached = m_variantCache[i];
        if(!(cached.key == key))
          continue;
        if(cached.useSER != useSER)  // built with the other SER setting: only the module is reusable
        {
          vkDestroyPipeline(m_device, cached.rtxPipeline, nullptr);
          vkDestroyPipeline(m_device, cached.rqPipeline, nullptr);
          resources.allocator.destroyBuffer(cached.sbtBuffer);
          cached = {.key = cached.key, .shaderModule = cached.shaderModule};
        }
        built = (technique == RenderTechnique::RayQuery ? cached.rqPipeline : cached.rtxPipeline) != VK_NULL_HANDLE;
        if(!built)
        {
          entry = cached;
          m_variantCache.erase(m_variantCache.begin() + i);
        }
        break;
      }
      if(built)
        continue;
      entry.useSER = useSER;
      entries.push_back(entry);
    }
  }
  if(entries.empty())
    return;

  m_prefetch       = std::move(entries);
  m_prefetchDone   = false;
  m_prefetchThread = std::thread(&PathTracer::runPrefetch, this, std::ref(resources), technique);
}

//--------------------------------------------------------------------------------------------------
// The prefetch thread: the Slang compile of each variant the cache has no module for, one after the
// other (one compiler), then their pipelines side by side (the driver compiles each one on a single
// thread). A variant that fails to compile is dropped, and not tried again until a shader reload.
void PathTracer::runPrefetch(Resources& resources, RenderTechnique technique)
{
  for(size_t i = 0; i < m_prefetch.size();)
  {
    VariantCacheEntry& entry = m_prefetch[i];
    if(entry.shaderModule == VK_NULL_HANDLE)
    {
      SCOPED_TIMER("Slang compile (prefetch)");
      std::vector<uint32_t> spirv;
      if(!compileSpirv(resources, entry.key, spirv))
      {
        LOGW("PathTracer::runPrefetch(): error compiling gltf_pathtrace.slang (%s)\n",
             VariantKey{}.shaderDiff(entry.key).c_str());
        {
          std::lock_guard<std::mutex> lock(m_compileMutex);
          m_prefetchFailed.push_back(entry.key);
        }
        m_prefetch.erase(m_prefetch.begin() + i);
        continue;
      }
      entry.shaderModule = createShaderModule(spirv.data(), spirv.size() * sizeof(uint32_t));
    }
    ++i;
  }

  std::vector<std::thread> builders;
  for(size_t i = 1; i < m_prefetch.size(); ++i)
    builders.push_back(
        std::thread(&PathTracer::buildPrefetchPipeline, this, std::ref(resources), technique, std::ref(m_prefetch[i])));
  if(!m_prefetch.empty())
    buildPrefetchPipeline(resources, technique, m_prefetch[0]);
  for(std::thread& t : builders)
    t.join();
  // Now, not at exit: a crash or a kill must not lose what these builds cost
  m_pipelineCache.save();
  m_prefetchDone = true;
}

// One prefetched variant's pipeline for `technique`, into its cache entry
void PathTracer::buildPrefetchPipeline(Resources& resources, RenderTechnique technique, VariantCacheEntry& entry) const
{
  const PipelineBuildInfo info{.module              = entry.shaderModule,
                               .useSER              = entry.useSER,
                               .dlssTransparency    = entry.key.dlssTransparency,
                               .shadowCatcher       = entry.key.shadowCatcher,
                               .catcherLightSamples = entry.key.catcherLightSamples,
                               .label = technique == RenderTechnique::RayQuery ? "RQ (prefetch)" : "RTX (prefetch)"};
  if(technique == RenderTechnique::RayQuery)
  {
    entry.rqPipeline = buildRqPipeline(info);
  }
  else
  {
    const RtxBuild rtx = buildRtxPipeline(resources, info);
    entry.rtxPipeline  = rtx.pipeline;
    entry.sbtBuffer    = rtx.sbtBuffer;
    entry.sbtRegions   = rtx.sbtRegions;
  }
}

//--------------------------------------------------------------------------------------------------
// Wait for the prefetch, if one runs, and put its entries at the front of the variant cache.
// Every path that compiles or swaps variants (or destroys them) calls this first.
void PathTracer::finishPrefetch(Resources& resources)
{
  std::lock_guard<std::mutex> prefetchLock(m_prefetchMutex);
  if(!m_prefetchThread.joinable())
    return;
  m_prefetchThread.join();
  m_prefetchDone = false;

  std::lock_guard<std::mutex> lock(m_compileMutex);
  for(VariantCacheEntry& entry : m_prefetch)
  {
    bool alreadyCached = false;  // not expected: the key left the cache when the prefetch began
    for(const VariantCacheEntry& cached : m_variantCache)
      alreadyCached |= cached.key == entry.key;
    if(alreadyCached)
      destroyCacheEntry(resources, entry);
    else
      m_variantCache.insert(m_variantCache.begin(), entry);
  }
  m_prefetch.clear();
}

//--------------------------------------------------------------------------------------------------
// Scene-optimized shader in the background. While the optimized build of the wanted variant is not
// ready, makeVariantKey() falls back to the all-features build: the same image, a little slower, and
// usually cached already, so a new scene or the checkbox never waits on a compile. Once nothing else
// is pending, the optimized variant (and its sibling) build as a prefetch, and the frame after it
// lands swaps it in like any cached variant. Runs on the render thread, at the start of prepareFrame().
void PathTracer::updateOptimalFallback(Resources& resources)
{
  const VariantKey wanted = wantedVariantKey(resources);
  if(!wanted.optimal || !resources.settings.backgroundOptimalShader)
  {
    m_optimalFallback = false;
    m_optimalFailed   = false;
    return;
  }

  bool ready  = false;
  bool failed = false;
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    const bool                  rq = m_renderTechnique == RenderTechnique::RayQuery;
    ready                          = m_compiled == wanted;
    for(const VariantCacheEntry& cached : m_variantCache)
      ready |= cached.key == wanted && cached.useSER == m_useSER && (rq ? cached.rqPipeline : cached.rtxPipeline) != VK_NULL_HANDLE;
    for(const VariantKey& key : m_prefetchFailed)
      failed |= key == wanted;
  }
  if(ready != !m_optimalFallback)
    LOGI("[PathTracer] Optimized shader %s\n", ready ? "ready" : "not built yet: the all-features shader renders meanwhile");
  m_optimalFallback = !ready;
  m_optimalFailed   = !ready && failed;  // the all-features shader keeps rendering until a shader reload

  // Start the build once the fallback renders and no other prefetch runs
  if(ready || failed || m_prefetchThread.joinable() || getPendingCompileWork(resources).any())
    return;
  std::vector<VariantKey> keys{wanted};
  if(const std::optional<VariantKey> sibling = siblingVariant(wanted))
    keys.push_back(*sibling);
  LOGI("[PathTracer] Building the optimized shader in the background\n");
  startPrefetch(resources, keys);
}

// Which shader renders now: the optimized one, or the all-features one (by choice, while the optimized one builds, or after it failed).
PathTracer::ShaderStatus PathTracer::getShaderStatus(const Resources& resources) const
{
  if(!resources.settings.optimalShader)
    return ShaderStatus::eAllFeatures;
  if(m_optimalFailed)
    return ShaderStatus::eFailed;
  return m_optimalFallback ? ShaderStatus::eBuilding : ShaderStatus::eOptimized;
}

// The path trace as the status bar reports it: progress, speed, the denoisers, the sizes and the shader.
PathTracer::Status PathTracer::getStatus(const Resources& resources)
{
  // Every denoiser that is on, with the one whose image is on screen, chosen as GltfRenderer::runTonemapPass
  // does: DLSS-RR's image while it has the frames (see updateDlssPhase()) or while the hand-off blends from
  // it, else the display buffer. A denoiser that is on but not displayed, the noisy image selected by hand
  // or before its first denoise, is not marked.
  const bool dlssOn = isDlssEnabled();
  const bool dlssImage = dlssOn && ((!isAccumulationDenoiserEnabled() || m_dlssPhase) || handoffImage(resources) != nullptr);
  const DisplayBuffer view = resources.settings.displayBuffer;

  std::vector<Denoiser> denoisers;
  if(dlssOn)
    denoisers.push_back({"DLSS-RR", dlssImage});
#if defined(USE_OPTIX_DENOISER)
  if(m_optix->isEnabled())
    denoisers.push_back({"OptiX", !dlssImage && view == DisplayBuffer::eOptixDenoised});
#endif
#if defined(USE_OIDN_DENOISER)
  if(m_oidn->isEnabled())
    denoisers.push_back({"OIDN", !dlssImage && view == DisplayBuffer::eOidnDenoised});
#endif

  return Status{
      .shader          = getShaderStatus(resources),
      .samples         = m_totalSamplesAccumulated,
      .maxSamples      = std::max(resources.settings.maxSamples, 1),
      .samplesPerFrame = m_frameSamples,
      .msppPerSecond   = m_throughputRollingAvg.getAverage(),
      .pathTraceMs     = averageGpuMs(pathTraceTimerName()),
      .denoisers       = std::move(denoisers),
      .renderSize      = m_renderSize,
      .outputSize      = resources.gBuffers.getSize(),
  };
}


//--------------------------------------------------------------------------------------------------
// Auto SPP starts over from one sample per frame, e.g. on a new target: the throughput search measures again
void PathTracer::restartAdaptiveSampling()
{
  m_adaptiveSamples  = MIN_SAMPLES_PER_PIXEL;
  m_throughputSearch = {};
  m_frameRateControl.restart();
}

//--------------------------------------------------------------------------------------------------
// Update adaptive sampling based on frame timing
void PathTracer::updateAdaptiveSampling(Resources& resources)
{
  // DLSS alone traces one sample per frame. With OptiX or OIDN, its frame 0 does (setupPushConstant),
  // and Auto SPP climbs over the frames after it from the reset below.
  if(isDlssEveryFrame())
    return;

  if(!m_adaptiveSampling || !m_profilerTimeline)
    return;

  // Another pipeline renders the frames (Rendering Pipeline, SER, Optimize Shader, a shader reload):
  // its cost per sample differs, so the count is found again, which also shows the change in throughput
  const uint64_t pipelineKey = (uint64_t(m_pipelineGeneration.load()) << 1) | uint64_t(m_renderTechnique);
  if(pipelineKey != m_adaptivePipelineKey)
  {
    m_adaptivePipelineKey = pipelineKey;
    restartAdaptiveSampling();
  }

  // Wall time since the previous rendered frame: once the count is steady, what a frame costs end to
  // end, the path trace and everything else in the frame (tonemapper, submit, the CPU loop)
  const auto   now        = std::chrono::steady_clock::now();
  const double wallMs     = std::chrono::duration<double, std::milli>(now - m_lastAdaptiveFrameTime).count();
  m_lastAdaptiveFrameTime = now;
  const double prevWallMs = std::exchange(m_prevAdaptiveWallMs, wallMs);

  // Reset samples when frame count resets to 0 (scene change, etc.), so the first frames after a change
  // stay responsive. The throughput search keeps what it found: it serves runs nobody interacts with.
  if(resources.frameCount == 0)
  {
    if(m_performanceTarget != PerformanceTarget::eThroughput)
    {
      m_adaptiveSamples = MIN_SAMPLES_PER_PIXEL;
      m_frameRateControl.restart();  // a new view: climb again to its count
    }
    return;
  }

  // Don't adjust on the first few frames to allow for stabilization
  if(resources.frameCount < 5)
    return;

  // Frames DLSS-RR keeps (see updateDlssPhase()) trace one sample at its smaller size: no measure of the count
  if(m_dlssPhase && isDlssEnabled() && isAccumulationDenoiserEnabled())
    return;

  // The profiler reports a GPU time frames after it was recorded. The throughput search compares counts,
  // so it waits until every frame the time can come from traced the current count (not a frame ended
  // early on a stop, nor the count before). The frame-rate targets step by one, where that lag is small.
  if(m_performanceTarget == PerformanceTarget::eThroughput
     && std::any_of(m_recentFrameSamples.begin(), m_recentFrameSamples.end(),
                    [&](int samples) { return samples != m_adaptiveSamples; }))
    return;

  // Get timing information for the path tracing section
  nvutils::ProfilerTimeline::TimerInfo timerInfo;
  std::string                          apiName;

  if(m_profilerTimeline->getFrameTimerInfo(pathTraceTimerName(), timerInfo, apiName))
  {
    // Convert from microseconds to milliseconds
    double currentFrameTimeMs = timerInfo.gpu.last / 1000.0;

    // Throughput counts the whole frame: several samples per frame pay off by sharing the per-frame
    // work, which the path-trace timer does not see
    if(m_performanceTarget == PerformanceTarget::eThroughput)
      m_adaptiveSamples =
          m_throughputSearch.update(m_adaptiveSamples, wallMs, getTargetFrameTimeMs(), MAX_ADAPTIVE_SAMPLES_PER_PIXEL);
    else
    {
      // The frame before too: one hitch (a stall, a resize) is not a slow view
      const double wallMin = std::min(wallMs, prevWallMs);
      m_adaptiveSamples = m_frameRateControl.update(m_adaptiveSamples, currentFrameTimeMs, wallMin, getTargetFrameTimeMs(),
                                                    MIN_SAMPLES_PER_PIXEL, MAX_ADAPTIVE_SAMPLES_PER_PIXEL);
    }
  }
}


void PathTracer::updateStatistics(Resources& resources)
{


  // Update rolling average throughput calculation using wall-clock time
  {
    // Time elapsed for this frame (wall-clock time from user perspective)
    float wallClockFrameTime = std::max(ImGui::GetIO().DeltaTime, 1e-6f);

    // Total number of pixels in the image
    VkExtent2D imageSize   = resources.gBuffers.getSize();
    uint64_t   totalPixels = static_cast<uint64_t>(imageSize.width) * static_cast<uint64_t>(imageSize.height);

    // Calculate mega-sample-pixels per second of wall-clock time
    // This tells the user how much rendering work is being done per real-world second
    const float MEGA_SCALE_FACTOR = 1000000.0f;  // Convert to mega-sample-pixels
    float       megaSamplePixelsPerSecond =
        (static_cast<float>(m_frameSamples) * static_cast<float>(totalPixels) / MEGA_SCALE_FACTOR) / wallClockFrameTime;

    // Update rolling average with wall-clock throughput for this frame
    m_throughputRollingAvg.addValue(megaSamplePixelsPerSecond);
  }

  // Track total samples accumulated
  m_totalSamplesAccumulated += m_frameSamples;
  std::rotate(m_recentFrameSamples.begin(), m_recentFrameSamples.begin() + 1, m_recentFrameSamples.end());
  m_recentFrameSamples.back()  = m_frameSamples;
  resources.accumulatedSamples = m_totalSamplesAccumulated;
}

void PathTracer::traceRays(VkCommandBuffer cmd, VkExtent2D renderingSize, Resources& resources)
{
  if(m_renderTechnique == RenderTechnique::RayQuery)
    renderRayQuery(cmd, renderingSize, resources);
  else
    renderRayTrace(cmd, renderingSize, resources);
}

//--------------------------------------------------------------------------------------------------
// The medium the camera is in, for every camera path to start in (probeCameraMedium in
// gltf_pathtrace.slang): one thread of the path tracer's own pipeline, before the frame's paths.
void PathTracer::probeCameraMedium(VkCommandBuffer cmd, Resources& resources, const shaderio::PathtracePushConstant& pushConst)
{
  auto timerSection = m_profiler->cmdFrameSection(cmd, "Camera medium");

  // The previous frame's paths may still be reading it
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);

  shaderio::PathtracePushConstant probe = pushConst;
  probe.flags |= shaderio::ePtProbeCameraMedium;
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(probe), &probe);
  traceRays(cmd, {1, 1}, resources);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(pushConst), &pushConst);
}

void PathTracer::renderRayQuery(VkCommandBuffer cmd, VkExtent2D renderingSize, Resources& resources)
{
  // Create pipeline if it doesn't exist
  if(m_rqPipeline == VK_NULL_HANDLE)
  {
    createRqPipeline(resources);
  }

  // Bind the shader to use
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_rqPipeline);
  bindComputeSets(cmd, resources);

  // Dispatch the compute shader
  VkExtent2D numGroups = nvvk::getGroupCounts(renderingSize, VkExtent2D{PT_WORKGROUP_X, PT_WORKGROUP_Y});
  vkCmdDispatch(cmd, numGroups.width, numGroups.height, 1);
}

// What every compute pipeline of the path tracer's layout reads: the scene, the environment, the sky
void PathTracer::bindComputeSets(VkCommandBuffer cmd, Resources& resources) const
{
  // Bind the descriptor set: TLAS, output image, textures, etc. (Set: 0)
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &resources.descriptorSet, 0, nullptr);

  // Set the Descriptor for HDR (Set: 2)
  VkDescriptorSet hdrDescSet = resources.hdrIbl.getDescriptorSet();
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 2, 1, &hdrDescSet, 0, nullptr);

  // Set the Descriptor for the physical sky's LUTs (Set: 3) -- aerial perspective. Bound whatever
  // the environment is; the shader reads it only when the frame says the sky is the physical one.
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 3, 1, &resources.skyLutDescriptorSet, 0, nullptr);

  pushDescriptorSet(cmd, resources, VK_PIPELINE_BIND_POINT_COMPUTE);
}

//--------------------------------------------------------------------------------------------------
// Beta caustics: one thread per photon of this frame, which leave their splats in the buffer
// the paths add to their pixels and their landing places in the photon map, then the map's grid.
void PathTracer::traceCaustics(VkCommandBuffer cmd, Resources& resources, const shaderio::PathtracePushConstant& pushConst)
{
  if(pushConst.caustics == nullptr || m_caustics.photonGroups() == 0)
    return;  // Off, or nothing casts a caustic: the per-frame cost of the feature is this test

  nvvk::ProfilerGpuTimer::FrameSection timerSection = m_profiler->cmdFrameSection(cmd, "Caustics");

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, causticPipeline("causticMain"));
  bindComputeSets(cmd, resources);
  vkCmdDispatch(cmd, m_caustics.photonGroups(), 1, 1);

  // The grid over the photons that landed, which the paths gather from
  m_caustics.cmdBuildGrid(cmd);
  // The grid's passes have a pipeline layout of their own, which leaves the push constants of this one undefined:
  // push them again, for the paths
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(pushConst), &pushConst);

  // The paths read the splats and the map
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);
}

// The compute pipeline of one of the caustic entry points of the live module, built the first time
VkPipeline PathTracer::causticPipeline(const char* entry)
{
  const int dlssTransparency = currentDlssTransparency();
  for(size_t i = 0; i < m_causticPipelines.size(); i++)
  {
    const CausticPipeline& p = m_causticPipelines[i];
    if(p.module == m_shaderModule && p.useSER == m_useSER && p.dlssTransparency == dlssTransparency
       && std::string_view(p.entry) == entry)
      return p.pipeline;
  }
  const VkPipeline pipeline = buildRqPipeline(
      {.module = m_shaderModule, .useSER = m_useSER, .dlssTransparency = dlssTransparency, .label = "Caustics", .entry = entry});
  m_causticPipelines.push_back({m_shaderModule, m_useSER, dlssTransparency, entry, pipeline});
  return pipeline;
}

void PathTracer::renderRayTrace(VkCommandBuffer cmd, VkExtent2D renderingSize, Resources& resources)
{
  // Create pipeline if it doesn't exist
  if(m_rtxPipeline == VK_NULL_HANDLE)
  {
    createRtxPipeline(resources);
  }

  // Bind the ray tracing pipeline
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_rtxPipeline);

  // Bind the descriptor set: TLAS, output image, textures, etc. (Set: 0)
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pipelineLayout, 0, 1, &resources.descriptorSet, 0, nullptr);

  // Set the Descriptor for HDR (Set: 2)
  VkDescriptorSet hdrDescSet = resources.hdrIbl.getDescriptorSet();
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pipelineLayout, 2, 1, &hdrDescSet, 0, nullptr);

  // Set the Descriptor for the physical sky's LUTs (Set: 3) -- aerial perspective.
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pipelineLayout, 3, 1,
                          &resources.skyLutDescriptorSet, 0, nullptr);

  pushDescriptorSet(cmd, resources, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);


  vkCmdTraceRaysKHR(cmd, &m_sbtRegions.raygen, &m_sbtRegions.miss, &m_sbtRegions.hit, &m_sbtRegions.callable,
                    renderingSize.width, renderingSize.height, 1);
}

void PathTracer::denoiseDlss(VkCommandBuffer cmd, Resources& resources)
{
#if defined(USE_DLSS)
  auto timerSection = m_profiler->cmdFrameSection(cmd, "DLSS");

  // #DLSS - Denoising.
  const glm::mat4& view = resources.cameraManip->getViewMatrix();
  const glm::mat4& proj = resources.cameraManip->getPerspectiveMatrix();

  m_dlss->evaluate(cmd, view, proj);

  // Memory barrier to ensure DLSS operations are complete before blit operations
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

  {
    // Blit the selection image from the DLSS GBuffer (different resolution) to the Renderer GBuffer Selection
    const VkExtent2D innerSz   = m_dlss->getRenderSize();
    VkOffset3D       minCorner = {0, 0, 0};
    VkImageBlit      blitRegions{
             .srcSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
             .srcOffsets     = {minCorner, {int(innerSz.width), int(innerSz.height), 1}},
             .dstSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
             .dstOffsets = {minCorner, {int(resources.gBuffers.getSize().width), int(resources.gBuffers.getSize().height), 1}},
    };
    vkCmdBlitImage(cmd, m_dlss->getRrImage(shaderio::OutputImage::eSelectImage), VK_IMAGE_LAYOUT_GENERAL,
                   resources.gBuffers.getColorImage(Resources::eImgSelection), VK_IMAGE_LAYOUT_GENERAL, 1, &blitRegions,
                   VK_FILTER_NEAREST);  // ObjectID in .r, no interpolation

    // Ensure the blit operation completes before any subsequent reads from this image
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);
  }
#endif
}

shaderio::PathtracePushConstant PathTracer::setupPushConstant(VkCommandBuffer cmd, Resources& resources, VkExtent2D renderingSize)
{
  // Current frame count, can be overridden by DLSS
  int frameCount = resources.frameCount;

  // Handle frame reset detection (needed for both adaptive and non-adaptive modes). The first frame
  // after a DLSS frame starts over too: DLSS's denoised image is no sample of the accumulation, and the
  // per-pixel buffers (shadow catcher) were indexed at DLSS's render size. That frame is the takeover,
  // or any frame where an accumulation denoiser turned on while DLSS ran.
  const bool useDlss = getEffectiveDlssEnabled(resources);
  if(resources.frameCount == 0 || m_takeover || (m_prevFrameDlss && !useDlss))
  {
    // Reset sample counter when scene/camera changes. Resources' copy too: what runs before
    // updateStatistics() this frame (the OptiX denoiser) must not see the previous accumulation's count.
    m_totalSamplesAccumulated    = 0;
    resources.accumulatedSamples = 0;
  }
  m_prevFrameDlss = useDlss;

  // Adjust focal distance if auto-focus is enabled
  if(m_autoFocus)
  {
    m_pushConst.focalDistance =
        static_cast<float>(glm::length(resources.cameraManip->getEye() - resources.cameraManip->getCenter()));
  }

  // The firefly clamp the shader gets: 0 (off), the user's value, or the value Auto was last given for the scene
  m_pushConst.fireflyClampThreshold = m_fireflyClamp < 0.0F ? autoFireflyClamp : m_fireflyClamp;

  // Samples per frame: the setting (ptSamples), Auto SPP's count, or 1 with DLSS
  int samplesPerFrame = m_adaptiveSampling ? m_adaptiveSamples : m_pushConst.numSamples;
#if defined(USE_DLSS)
  if(useDlss)
    samplesPerFrame = 1;

  // Halton jitter and frame-index counter.
  const Dlss::FrameContext fc = m_dlss->beginFrame();
  if(useDlss)
    frameCount = static_cast<int>(fc.frameIndex);

  // That earlier full-struct write is a prior transfer write to the same buffer, so order this second
  // update after it (and after the compute-visibility barrier that followed it) to avoid a WRITE_AFTER_WRITE.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

  // Patch only the 8-byte jitter slot; the rest of SceneFrameInfo was already written by renderer.cpp::renderFrame this frame.
  vkCmdUpdateBuffer(cmd, resources.bFrameInfo.buffer, offsetof(shaderio::SceneFrameInfo, jitter), sizeof(glm::vec2), &fc.jitter);
#endif

  m_pushConst.frameCount = frameCount;
  m_pushConst.renderSize = {renderingSize.width, renderingSize.height};
  // First-frame flag must use resources.frameCount so depth and ObjectID are written on app frame 0 and after
  // every reset (camera/scene change). The local frameCount can be overridden to a Halton index when DLSS
  // is on and never resets; using it for ePtFirstFrame would only write depth once and break selection/depth.
  m_pushConst.flags = (resources.frameCount == 0 ? shaderio::ePtFirstFrame : 0);
  m_pushConst.flags |= m_shadowTransmission ? shaderio::ePtShadowTransmission : 0;
#if defined(USE_DLSS)
  m_pushConst.flags |= useDlss ? shaderio::ePtUseDlss : 0;
#endif
  // Guides of the denoiser of the accumulation (OptiX or OIDN, one at a time, never with DLSS): accumulated
  // like the color into that denoiser's images, over the samples since they last restarted. Each
  // denoiser is told whether its guides are written, so a denoiser turned on restarts them.
  bool denoiserGuides      = false;
  m_pushConst.guideSamples = 0;
#if defined(USE_OPTIX_DENOISER)
  const bool useOptixDenoiser = getEffectiveOptixEnabled(resources);
  const int  optixGuides      = m_optix->updateGuideState(useOptixDenoiser, m_totalSamplesAccumulated);
  if(useOptixDenoiser)
    m_pushConst.guideSamples = optixGuides;
  denoiserGuides |= useOptixDenoiser;
#endif
#if defined(USE_OIDN_DENOISER)
  const bool useOidnDenoiser = getEffectiveOidnEnabled(resources);
  const int  oidnGuides      = m_oidn->updateGuideState(useOidnDenoiser, m_totalSamplesAccumulated);
  if(useOidnDenoiser)
    m_pushConst.guideSamples = oidnGuides;
  denoiserGuides |= useOidnDenoiser;
#endif
  m_pushConst.flags |= denoiserGuides ? shaderio::ePtDenoiserGuides : 0;
  // The frame ends exactly on Max Samples and on the counts --outputSamples saves, whatever the
  // samples per frame
  m_frameSamples           = sample_schedule::frameSamples(m_totalSamplesAccumulated, samplesPerFrame,
                                                           resources.settings.maxSamples, resources.sampleStops);
  m_pushConst.totalSamples = m_totalSamplesAccumulated;
  m_pushConst.frameInfo    = (shaderio::SceneFrameInfo*)resources.bFrameInfo.address;
  m_pushConst.gltfScene    = (shaderio::GltfScene*)resources.sceneVk.sceneDesc().address;
  m_pushConst.mouseCoord   = nvapp::ElementDbgPrintf::getMouseCoord();  // Use for debugging: printf in shader
  // Only a scene with a KHR_materials_volume material has a medium the camera can be in, and the
  // user may rule the probe out (see CameraMediumMode)
  // On names the medium, so it needs a volume material to name
  m_pushConst.cameraMedium         = nullptr;
  m_pushConst.cameraMediumMaterial = -1;
  if(resources.settings.cameraMedium != CameraMediumMode::eOff && resources.currentFeatureSet.has(nvvkgltf::SceneFeatureSet::eVolume))
  {
    bool findMedium = true;
    if(resources.settings.cameraMedium == CameraMediumMode::eOn)
    {
      m_pushConst.cameraMediumMaterial = resources.cameraMediumMaterial(resources.settings.cameraMediumMaterial);
      findMedium                       = m_pushConst.cameraMediumMaterial >= 0;
    }
    if(findMedium)
      m_pushConst.cameraMedium = (shaderio::CameraMedium*)m_cameraMediumBuffer.address;
  }

  // Beta caustics: this frame's photon pass, or null when the setting is off or nothing casts one
  bool causticsCompiled;
  {
    std::lock_guard<std::mutex> lock(m_compileMutex);
    causticsCompiled = m_compiled.caustics;  // The live module has the photon entry points
  }
  m_pushConst.caustics = m_caustics.cmdPrepare(cmd, resources, renderingSize, causticsCompiled);

  // Shadow catcher: the pair of sums its ratio is formed from, one entry per pixel
  m_pushConst.shadowCatcher = (shaderio::ShadowCatcherPixel*)updateShadowCatcherBuffer(resources, renderingSize);

  // #DLSS instance motion vectors: previous-frame render-node transforms (snapshotted at frame start
  // in GltfRenderer::onRender, only on frames where transforms actually changed). Bound only when DLSS
  // runs this frame AND the snapshot ran (dlssInstanceMotionActive); null otherwise so the shader
  // falls back to exact camera-only motion. The shader null-checks the pointer, so this is crash-safe.
#if defined(USE_DLSS)
  m_pushConst.prevRenderNodeObjectToWorld = (useDlss && resources.dlssInstanceMotionActive) ?
                                                (shaderio::float4x4*)resources.transformCompute.prevObjectToWorldAddress() :
                                                nullptr;
#else
  m_pushConst.prevRenderNodeObjectToWorld = nullptr;
#endif

  // Angular size of one pixel (radians). Same formula as the previous shader-side computePixelAngle():
  //   2 * |projInv[1][1]| / viewportHeight     where projInv[1][1] == tan(fovY/2) for a pinhole camera.
  // Constant across the dispatch, so we compute it once on the CPU instead of per ray.
  const glm::mat4 projInv = glm::inverse(resources.cameraManip->getPerspectiveMatrix());
  m_pushConst.pixelAngle  = 2.0f * std::abs(projInv[1][1]) / std::max(static_cast<float>(renderingSize.height), 1.0f);

  // numSamples is the setting (ptSamples); the shader gets this frame's count
  shaderio::PathtracePushConstant pushConst = m_pushConst;
  pushConst.numSamples                      = m_frameSamples;
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(shaderio::PathtracePushConstant), &pushConst);
  return pushConst;
}

//--------------------------------------------------------------------------------------------------
// Returns true iff DLSS will actually denoise this frame (strict): NGX is up, the inner GBuffer
// is populated, the user enabled DLSS-RR, AND the OptiX/OIDN-exclusivity rule lets DLSS run.
bool PathTracer::getEffectiveDlssEnabled(const Resources& resources) const
{
#if defined(USE_DLSS)
  const bool dlssActive = m_dlss->isActive();
  if(dlssActive && isAccumulationDenoiserEnabled())
    return m_dlssPhase;
  return dlssActive;
#else
  return false;
#endif
}

//--------------------------------------------------------------------------------------------------
bool PathTracer::isAccumulationDenoiserEnabled() const
{
  bool enabled = false;
#if defined(USE_OPTIX_DENOISER)
  enabled |= m_optix->isEnabled();
#endif
#if defined(USE_OIDN_DENOISER)
  enabled |= m_oidn->isEnabled();
#endif
  return enabled;
}

//--------------------------------------------------------------------------------------------------
// The DLSS hand-off: the accumulation denoiser it hands off to, the denoises so far, and when it ends
std::optional<DenoiserHandoff::Denoiser> PathTracer::handoffDenoiser(const Resources& resources) const
{
#if defined(USE_OPTIX_DENOISER)
  if(getEffectiveOptixEnabled(resources))
    return DenoiserHandoff::Denoiser{.view         = DisplayBuffer::eOptixDenoised,
                                     .image        = m_optix->getDescriptorImageInfo(OptiXDenoiser::eGBufferDenoised),
                                     .autoDenoise  = m_optix->isAutoDenoiseActive(),
                                     .denoiseCount = accumulationDenoiseCount()};
#endif
#if defined(USE_OIDN_DENOISER)
  if(getEffectiveOidnEnabled(resources))
    return DenoiserHandoff::Denoiser{.view         = DisplayBuffer::eOidnDenoised,
                                     .image        = m_oidn->getDescriptorImageInfo(OidnDenoiser::eGBufferDenoised),
                                     .autoDenoise  = m_oidn->isAutoDenoiseActive(),
                                     .denoiseCount = accumulationDenoiseCount()};
#endif
  return std::nullopt;
}

uint32_t PathTracer::accumulationDenoiseCount() const
{
  uint32_t count = 0;
#if defined(USE_OPTIX_DENOISER)
  count += m_optix->denoiseCount();
#endif
#if defined(USE_OIDN_DENOISER)
  count += m_oidn->denoiseCount();
#endif
  return count;
}

int PathTracer::handoffEnd(const Resources& resources) const
{
  return (m_dlssFrame0 && m_handoff.spp() > 0) ? std::min(m_handoff.spp(), resources.settings.maxSamples) : 0;
}

const VkDescriptorImageInfo* PathTracer::handoffImage(const Resources& resources) const
{
  const DisplayBuffer view = resources.settings.displayBuffer;
  if(view != DisplayBuffer::eOptixDenoised && view != DisplayBuffer::eOidnDenoised)
    return nullptr;
  return m_handoff.displayImage();
}

//--------------------------------------------------------------------------------------------------
bool PathTracer::keepOneAccumulationDenoiser(Resources& resources)
{
  bool restart = false;
#if defined(USE_OPTIX_DENOISER) && defined(USE_OIDN_DENOISER)
  if(m_optix->isEnabled() && m_oidn->isEnabled())
  {
    if(!m_optixWasOn && m_oidnWasOn)  // OptiX was turned on while OIDN was
      m_oidn->disable(resources);
    else
      restart = m_optix->disable(resources);
  }
  m_optixWasOn = m_optix->isEnabled();
  m_oidnWasOn  = m_oidn->isEnabled();
#endif
  return restart;
}

//--------------------------------------------------------------------------------------------------
// Determine if OptiX should actively denoise this frame
bool PathTracer::getEffectiveOptixEnabled(const Resources& resources) const
{
#if defined(USE_OPTIX_DENOISER)
  bool optixEnabled = m_optix->isEnabled();
#if defined(USE_DLSS)
  // OptiX-exclusivity rule: when DLSS-RR is also currently engaged (loading or active), DLSS
  // owns frame 0 and OptiX takes 1+. We treat eLoading the same as eActive here so the rule
  // doesn't flip mid-init (otherwise OptiX would run on frame 0 during the DLSS-RR async-init
  // window, then yield once DLSS becomes Active -- visibly inconsistent).
  const auto s           = m_dlss->state();
  const bool dlssEngaged = (s == Dlss::State::eLoading || s == Dlss::State::eActive);
  if(dlssEngaged && optixEnabled)
  {
    return !m_dlssPhase;
  }
#endif

  // Normal behavior when DLSS is off
  return optixEnabled;
#else
  return false;
#endif
}

//--------------------------------------------------------------------------------------------------
// Determine if OIDN should write its guides and denoise this frame. Same exclusivity rule as OptiX:
// with DLSS-RR also engaged, DLSS owns frame 0 and OIDN takes 1+.
bool PathTracer::getEffectiveOidnEnabled(const Resources& resources) const
{
#if defined(USE_OIDN_DENOISER)
  const bool oidnEnabled = m_oidn->isEnabled();
#if defined(USE_DLSS)
  const auto s           = m_dlss->state();
  const bool dlssEngaged = (s == Dlss::State::eLoading || s == Dlss::State::eActive);
  if(dlssEngaged && oidnEnabled)
    return !m_dlssPhase;
#endif
  return oidnEnabled;
#else
  return false;
#endif
}

//--------------------------------------------------------------------------------------------------
// Who denoises this frame when DLSS-RR and OptiX or OIDN are both on: DLSS-RR renders frame 0 of an
// accumulation and the accumulation denoiser the frames after it. In an interactive session DLSS-RR also
// keeps the frames that follow a view change until the view has been still for kDlssHold: a moving camera
// changes the view a few times a second, and the frames in between (1, 2, 3) would each swap the image
// to the other denoiser's and back. The first frame DLSS-RR does not have is the takeover.
void PathTracer::updateDlssPhase(const Resources& resources)
{
  const bool wasPhase = m_dlssPhase;
  const auto now      = std::chrono::steady_clock::now();
  if(resources.frameCount == 0)
  {
    m_lastViewChange = now;
    m_dlssPhase      = true;
  }
  else if(m_dlssPhase)
  {
    m_dlssPhase = resources.settings.dlssHold && now - m_lastViewChange < kDlssHold;
  }
  m_takeover = wasPhase && !m_dlssPhase && m_dlssFrame0;
}

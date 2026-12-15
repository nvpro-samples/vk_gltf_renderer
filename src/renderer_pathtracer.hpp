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

#pragma once

#include "settings_registry.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <glm/glm.hpp>

// Shader Input/Output
#include "shaders/shaderio.h"  // Shared between host and device

#include <nvvk/sbt_generator.hpp>
#include <nvutils/profiler.hpp>
#include "caustics.hpp"
#include "denoiser_handoff.hpp"
#include "renderer_base.hpp"
#include "sample_schedule.hpp"
#include "utils.hpp"
#include "pipeline_cache_util.hpp"
#include "scene_feature_detection.hpp"
#include "ui_busy_window.hpp"

// #DLSS
#if defined(USE_DLSS)
#include "dlss.hpp"
#endif

// #OPTIX
#if defined(USE_OPTIX_DENOISER)
#include "optix_denoiser.hpp"
#endif

// #OIDN
#if defined(USE_OIDN_DENOISER)
#include "oidn_denoiser.hpp"
#endif


class PathTracer : public BaseRenderer
{
public:
  PathTracer();
  ~PathTracer() override = default;

  enum class RenderTechnique
  {
    RayQuery,
    RayTracing
  };

  void onAttach(Resources& resources, nvvk::ProfilerGpuTimer* profiler) override;
  void setProfilerTimeline(nvutils::ProfilerTimeline* timeline) override
  {
    BaseRenderer::setProfilerTimeline(timeline);
#if defined(USE_OIDN_DENOISER)
    m_oidn->setProfilerTimeline(timeline);
#endif
  }
  void onDetach(Resources& resources) override;
  void onResize(VkCommandBuffer cmd, const VkExtent2D& size, Resources& resources) override;
  bool onUIRender(Resources& resources) override;
  void onRender(VkCommandBuffer cmd, Resources& resources) override;
  // Called instead of onRender() while the accumulation is complete
  void onAccumulationComplete(VkCommandBuffer cmd, Resources& resources);
  // The DLSS hand-off's image, to show instead of the denoiser's view (null when not shown)
  const VkDescriptorImageInfo* handoffImage(const Resources& resources) const;
  void                         onSceneInvalidated(Resources& resources) override;
  void                         notifyDlssContentReset(Resources& resources) override;

  void updateDlssResources(VkCommandBuffer cmd, Resources& resources);
  void updateOptiXResources(VkCommandBuffer cmd, Resources& resources);
  void pushDescriptorSet(VkCommandBuffer cmd, Resources& resources, VkPipelineBindPoint bindPoint) const;
  void createPipeline(Resources& resources) override;
  void createRqPipeline(Resources& resources);
  void createRtxPipeline(Resources& resources);
  bool compileShader(Resources& resources, bool fromFile = true) override;
  // User-initiated hot reload: drop cached variants and recompile from Slang source.
  bool reloadShader(Resources& resources);
  // Wait for the background shader builds and cache them. Before another Slang compile (the rasterizer's).
  void finishPrefetch(Resources& resources);
  void setBusyWindow(BusyWindow* busy) { m_busyWindow = busy; }

  // Register command line parameters
  /// Declare this subsystem's settings (command line + benchmark + MCP + persistence).
  // `restart` starts a new accumulation, for the settings a script changes without the UI's help
  void registerParameters(SettingsRegistry* settings, std::function<void()> restart = {});

  VkDevice                        m_device{};  // Vulkan device
  VkPipelineLayout                m_pipelineLayout{};
  VkPipeline                      m_rtxPipeline{};    // Ray tracing pipeline
  VkPipeline                      m_rqPipeline{};     // Ray tracing pipeline
  shaderio::PathtracePushConstant m_pushConst{};      // Information sent to the shader
  bool                            m_autoFocus{true};  // Enable auto-focus
  // The value the firefly clamp's Auto uses. GltfRenderer keeps it current (it needs the environment and the lights):
  // when the environment, the scene, the lights or the HDR intensity change, not on every frame or sky bake.
  float              autoFireflyClamp{0.0F};
  [[nodiscard]] bool fireflyClampIsAuto() const { return m_fireflyClamp < 0.0F; }
  VkShaderModule     m_shaderModule{};  // Shader module for RTX

  nvvk::PipelineCacheManager m_pipelineCache{};  // Pipeline cache for faster creation

  // Shader Binding Table (SBT)
  nvvk::Buffer                m_sbtBuffer{};   // Buffer for the Shader Binding Table
  nvvk::SBTGenerator::Regions m_sbtRegions{};  // The SBT regions (raygen, miss, chit, ahit)

  // Ray tracing properties
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR m_rtPipelineProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
  VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT m_reorderProperties{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_EXT};

  bool m_supportSER{false};      // True when the device supports SER (Shader Execution Reordering).
  bool m_supportRayQuery{true};  // False where the driver cannot build the ray-query pipeline (see onAttach).

  // Path-traced depth when the G-buffer depth format cannot be a storage image (D32_SFLOAT on AMD):
  // the shader writes it into m_depthStaging, and the first frame copies it into the depth buffer.
  bool               m_depthViaStaging{false};
  bool               m_depthCopyable{true};  // The depth format is 32-bit float, so the staged depth can be copied in
  nvvk::RenderTarget m_depthStaging;         // R32_SFLOAT, G-buffer size
  nvvk::Buffer       m_depthCopyBuffer;      // Bridge for the color -> depth copy (no direct image copy between them)
  std::vector<int>   m_volumeMaterialList;   // Camera Medium picker: the volume materials, listed while it is open
  nvvk::Buffer       m_cameraMediumBuffer;   // shaderio::CameraMedium: the medium camera paths start in
  bool               m_useSER{true};         // Requested SER state; clamped to m_supportSER each frame.
  // The firefly clamp as chosen (ptFireflyClamp): 0 is Off, above 0 the user's value, below 0 Auto. The threshold the
  // shader gets (m_pushConst.fireflyClampThreshold) is made from it every frame: in Auto, from autoFireflyClamp.
  float                  m_fireflyClamp{-1.0F};
  static constexpr float FIREFLY_CLAMP_AUTO = -1.0F;  // The value of m_fireflyClamp that means Auto
  bool m_shadowTransmission{true};  // Shadow rays pass through transmissive surfaces (biased; see ePtShadowTransmission).
  bool m_pipelineUseSER{false};     // SER value the currently-live pipelines were built with.

  // Variant pipeline cache: avoids slow pipeline (re)compilation by reusing previously built
  // VkShaderModule and pipelines for a given VariantKey. LRU-limited (see kVariantCacheMaxEntries).
  struct VariantKey
  {
    bool wireframe = false;  // True when the shader is the wireframe build.
    bool visualize = false;  // True when the debug-visualization code is compiled in (USE_VISUALIZE).
    bool omm       = false;  // True when the ray-query entry points opt in to opacity micromaps (USE_OMM).
    bool optimal   = false;  // True when the shader is the scene-aware optimized build; false is the universal build.
    // The next two only exist in an optimal key. The universal build compiles both in and lets the
    // push-constant flags choose (USE_UNIVERSAL), so its key never varies with the denoisers.
    bool dlss      = false;  // True on the frames DLSS renders (drives USE_DLSS_SHADER: DLSS's guide captures).
    bool dlssGuide = false;  // True when guide-buffer capture is compiled in (USE_GUIDE_SHADER: DLSS, OptiX or OIDN).
    bool caustics  = false;  // True when the beta caustics are compiled in (USE_CAUSTICS).
    nvvkgltf::SceneFeatureSet features{};  // only meaningful when `optimal == true`
    int dlssTransparency = 0;  // USE_DLSS_TRANSP the pipeline was specialized with (Dlss::TransparencyMode).
    int shadowCatcher = 0;  // USE_SHADOW_CATCHER the pipeline was specialized with (1 = the infinite plane catches shadows).
    int catcherLightSamples = 1;  // CATCHER_LIGHT_SAMPLES the pipeline was specialized with.

    // Same SPIR-V: every shader macro matches. dlssTransparency is a pipeline specialization
    // constant, not a macro, so it is left out. dlss and dlssGuide are compared in every mode (they
    // drive USE_DLSS_SHADER / USE_GUIDE_SHADER independently of optimal); the full extension feature
    // set only matters for the optimal build.
    bool sameShader(const VariantKey& o) const
    {
      return wireframe == o.wireframe && visualize == o.visualize && omm == o.omm && optimal == o.optimal && dlss == o.dlss
             && dlssGuide == o.dlssGuide && caustics == o.caustics && (optimal ? (features == o.features) : true);
    }
    bool operator==(const VariantKey& o) const
    {
      return sameShader(o) && dlssTransparency == o.dlssTransparency && shadowCatcher == o.shadowCatcher
             && catcherLightSamples == o.catcherLightSamples;
    }
    // The fields sameShader() sees differ on, e.g. "omm 0->1, dlss 1->0", for the recompile log.
    std::string shaderDiff(const VariantKey& to) const;
  };
  VariantKey m_compiled{};  // The variant the live shader module and pipelines were built as. Guarded by m_compileMutex.

  // Variant cache entry: stores a shader module, RTX/RQ pipelines, and SBT for a given VariantKey.
  struct VariantCacheEntry
  {
    VariantKey                  key;
    VkShaderModule              shaderModule = VK_NULL_HANDLE;
    VkPipeline                  rtxPipeline  = VK_NULL_HANDLE;
    VkPipeline                  rqPipeline   = VK_NULL_HANDLE;
    bool                        useSER       = false;  // SER value the cached pipelines were built with.
    nvvk::Buffer                sbtBuffer{};           // Buffer for the SBT (Shader Binding Table)
    nvvk::SBTGenerator::Regions sbtRegions{};          // The SBT regions (raygen, miss, chit, ahit)
  };
  std::vector<VariantCacheEntry> m_variantCache;  // MRU front, LRU back
  static constexpr size_t        kVariantCacheMaxEntries = 8;

  // Saves active shader/pipeline/SBT to cache by VariantKey; switches to `newKey`.
  // On hit, restores cached handles and returns true; on miss, clears handles for rebuild.
  // LRU-evicted SBTs are freed via Resources.
  bool       swapVariant(Resources& resources, const VariantKey& newKey);
  void       destroyVariantCache(Resources& resources);
  VariantKey makeVariantKey(const Resources& resources) const;  // The variant the current settings ask for.
  // Swaps in the wanted variant if it is cached (cheap; no BusyWindow). Leaves live handles alone on a miss.
  bool tryRestoreCachedVariant(Resources& resources);
  void destroyCacheEntry(Resources& resources, VariantCacheEntry& entry);
  // The universal variants render whenever anything else is still building, so the LRU never evicts them.
  static bool isPinnedVariant(const VariantKey& key) { return !key.optimal && !key.visualize && !key.wireframe; }

  // Prefetch: variants built on a background thread and added to the cache when done. The driver
  // compiles a pipeline on a single thread, so building them beside the live one costs little wall time.
  // - The sibling: the variant the frames after this one switch to with no settings change (see
  //   siblingVariant()), built while the live one builds.
  // - The scene-optimized variant (and its sibling), built while the all-features one renders (see
  //   updateOptimalFallback()).
  std::optional<VariantKey> siblingVariant(const VariantKey& key) const;
  void                      prefetchSiblingVariant(Resources& resources);  // On the compile worker.
  void                      startPrefetch(Resources& resources, const std::vector<VariantKey>& keys);
  void                      runPrefetch(Resources& resources, RenderTechnique technique);  // The prefetch thread.
  void       buildPrefetchPipeline(Resources& resources, RenderTechnique technique, VariantCacheEntry& entry) const;
  void       updateOptimalFallback(Resources& resources);
  VariantKey wantedVariantKey(const Resources& resources) const;  // makeVariantKey() without the optimal fallback.
  std::vector<VariantCacheEntry> m_prefetch;  // Owned by m_prefetchThread until finishPrefetch() joins it.
  std::vector<VariantKey> m_prefetchFailed;  // Prefetched variants whose Slang compile failed. Guarded by m_compileMutex.
  std::thread       m_prefetchThread;
  std::atomic<bool> m_prefetchDone{false};     // m_prefetchThread is done, so joining it does not block.
  std::mutex        m_prefetchMutex;           // Serializes starting and finishing a prefetch.
  std::atomic<bool> m_optimalFallback{false};  // The optimized variant is not built yet: render the all-features one.
  std::atomic<bool> m_optimalFailed{false};    // The optimized variant failed to compile (retried on a shader reload).

  BusyWindow* m_busyWindow{nullptr};  // Modal shown during async shader/pipeline compile.
  std::mutex  m_compileMutex;         // Guards compile metadata and live pipeline handles.
  std::thread m_compileThread;        // Joined in onDetach().

  // Pipeline builders: they touch no live handle, so the sibling prefetch runs them on its own thread.
  struct RtxBuild
  {
    VkPipeline                  pipeline = VK_NULL_HANDLE;
    nvvk::Buffer                sbtBuffer{};
    nvvk::SBTGenerator::Regions sbtRegions{};
  };
  struct PipelineBuildInfo
  {
    VkShaderModule module              = VK_NULL_HANDLE;
    bool           useSER              = false;  // USE_SER specialization constant
    int            dlssTransparency    = 0;      // USE_DLSS_TRANSP specialization constant (Dlss::TransparencyMode)
    int            shadowCatcher       = 0;      // USE_SHADOW_CATCHER specialization constant
    int            catcherLightSamples = 1;      // CATCHER_LIGHT_SAMPLES specialization constant
    const char*    label               = "";     // Log prefix, e.g. "RTX (prefetch)"
    const char*    entry = "computeMain";        // The entry point of the module to build the compute pipeline for
  };
  VkPipeline buildRqPipeline(const PipelineBuildInfo& info) const;
  RtxBuild   buildRtxPipeline(Resources& resources, const PipelineBuildInfo& info) const;
  int        currentDlssTransparency() const;  // The DLSS transparency mode the pipelines are specialized with.
  // 1 while the infinite plane is a shadow catcher: the pipelines are specialized with it, so the
  // catcher's per-pixel state and its buffer cost nothing in every other frame. This is the wanted
  // value, from the settings; what the live pipelines were built with is m_compiled.shadowCatcher.
  static int currentShadowCatcher(const Resources& resources);
  // How many light samples a catcher hit pairs: more than one only where the frame traces a single
  // path per pixel and has no accumulation behind it, which is every frame DLSS renders.
  int currentCatcherLightSamples(const Resources& resources) const;

  // Shadow catcher: one shaderio::ShadowCatcherPixel per pixel of the traced region, the pair of
  // sums the ratio estimator divides (see gltf_pathtrace.slang::processPixel). Allocated while the
  // catcher is on, grow-only like the caustic splats, and freed behind the frames in flight when it
  // turns off. Returns the device address for the push constant, 0 when there is none.
  VkDeviceAddress updateShadowCatcherBuffer(Resources& resources, VkExtent2D renderSize);
  nvvk::Buffer    m_shadowCatcherBuffer{};
  // gltf_pathtrace.slang for `key`, into `spirv`: from the SPIR-V cache (spirv_cache.hpp) when this variant was built
  // before, else compiled and stored.
  bool           compileSpirv(Resources& resources, const VariantKey& key, std::vector<uint32_t>& spirv);
  VkShaderModule createShaderModule(const void* code, size_t codeSize) const;

  // The default rendering technique
  RenderTechnique m_renderTechnique{RenderTechnique::RayQuery};

  // Beta caustics (caustics.hpp): the photon pass runs before the paths, as a compute pipeline of
  // the live module's own causticMain. A pipeline is kept per module (and specialization) for as long as the
  // module lives: the variant cache swaps modules in and out (DLSS-RR with OIDN does it every frame), and
  // building one costs hundreds of milliseconds.
  struct CausticPipeline
  {
    VkShaderModule module           = VK_NULL_HANDLE;
    bool           useSER           = false;
    int            dlssTransparency = 0;
    const char*    entry            = "";  // causticMain (the photons)
    VkPipeline     pipeline         = VK_NULL_HANDLE;
  };
  Caustics                     m_caustics;
  std::vector<CausticPipeline> m_causticPipelines;
  void                         forgetCausticPipelines(VkShaderModule module);  // Before the module is destroyed
  VkPipeline                   causticPipeline(const char* entry);             // Of the live module, built when missing
  void traceCaustics(VkCommandBuffer cmd, Resources& resources, const shaderio::PathtracePushConstant& pushConst);

  // The Settings panel: one tab per concern. Each tab method returns true when
  // a value changed. eAdvanced is the gear tab at the right of the bar.
  enum class SettingsTab
  {
    eSampling,
    eTransport,
    eCaustics,
    eLens,
    eAdvanced,
    eCount
  };
  // The settings a tab shows right now, for its changed-from-default dot and its reset. A value the
  // tab hides (Samples per Frame under Auto SPP, say) is left out: it would mark the tab for
  // something the user cannot see.
  struct TabSettings
  {
    std::array<const void*, 16> storage{};
    int                         count = 0;
    void                        add(const void* settingStorage) { storage[count++] = settingStorage; }
  };
  // A tab of the Settings panel: what the bar shows for it
  struct TabDesc
  {
    SettingsTab       tab   = SettingsTab::eSampling;
    const char*       label = nullptr;  // The visible text: padded, so the dot has room
    const char*       id    = nullptr;
    ImGuiTabItemFlags flags = ImGuiTabItemFlags_None;
    const char*       hint  = nullptr;
  };
  TabSettings       tabSettings(SettingsTab tab, const Resources& resources) const;
  bool              isTabChanged(SettingsTab tab, const Resources& resources) const;
  void              resetTab(SettingsTab tab, Resources& resources);  // the caller restarts the accumulation
  bool              uiSamplingTab(Resources& resources);
  bool              uiTransportTab(Resources& resources);
  bool              uiCausticsTab();
  bool              uiLensTab(Resources& resources, float apertureMax);
  bool              uiAdvancedTab(Resources& resources);
  SettingsRegistry* m_settingsRegistry{};  // Where the defaults live, set by registerParameters()

  // Adaptive sampling for performance optimization
  void                                  updateAdaptiveSampling(Resources& resources);
  void                                  restartAdaptiveSampling();
  sample_schedule::ThroughputSearch     m_throughputSearch;         // Auto SPP's Throughput target
  sample_schedule::FrameRateControl     m_frameRateControl;         // Auto SPP's frame-rate targets
  double                                m_prevAdaptiveWallMs{0.0};  // Wall time of the frame before
  std::chrono::steady_clock::time_point m_lastAdaptiveFrameTime;    // When the previous frame was rendered
#if defined(USE_OPTIX_DENOISER)
  // The "Optix denoiser" profiler section's GPU time: the CUDA-measured invoke, per in-flight frame slot
  std::array<double, nvutils::ProfilerTimeline::MAX_FRAME_DELAY> m_optixGpuUs{};
  nvutils::ProfilerTimeline::GpuTimeProvider                     m_optixTimeProvider{
                          .apiName = "CUDA",
                          .frameFunction = [this](nvutils::ProfilerTimeline::FrameSectionID sec, nvutils::ProfilerTimeline::GpuTimeRange& gpuRange) {
        // CUDA's clock, only the duration is meaningful (clockDomain 0)
        gpuRange = {0.0, m_optixGpuUs[sec.subFrame]};
        return true;
      }};
#endif
  bool m_optixWasOn{false};  // keepOneAccumulationDenoiser(): last frame's state
  bool m_oidnWasOn{false};
  // DLSS-RR rendered frame 0 of this accumulation, and an accumulation denoiser (OptiX, OIDN) takes the
  // frames after it: DLSS's image is no sample of the accumulation, and the hand-off blends from it
  bool m_dlssFrame0{false};
  // DLSS-RR's part of an accumulation when OptiX or OIDN is also on: frame 0, and, in an interactive session,
  // the frames after it until the view has been still for kDlssHold (see updateDlssPhase()). While a camera
  // moves, frames reach 1, 2, 3 between two changes: without the hold the image would swap between DLSS-RR's
  // and the accumulation denoiser's several times a second.
  bool m_dlssPhase{false};
  bool m_takeover{false};  // The first frame the accumulation denoiser has after DLSS-RR's
  // DLSS-RR rendered the previous frame, at its render size: the next frame without it starts over
  bool                                       m_prevFrameDlss{false};
  std::chrono::steady_clock::time_point      m_lastViewChange{};
  static constexpr std::chrono::milliseconds kDlssHold{300};
  DenoiserHandoff                            m_handoff;
  std::atomic<uint32_t> m_pipelineGeneration{0};   // Bumped whenever a new or swapped pipeline is installed
  uint64_t              m_adaptivePipelineKey{0};  // Pipeline (generation, technique) Auto SPP was found with
  bool                  m_adaptiveSampling{true};
  int m_adaptiveSamples{MIN_SAMPLES_PER_PIXEL};  // Auto SPP's samples per frame; ptSamples keeps the user's value
  int m_totalSamplesAccumulated{0};              // Track total samples separately
  int m_frameSamples{1};      // Samples per pixel traced this frame: ptSamples, fewer on a frame that ends on a stop
  VkExtent2D m_renderSize{};  // What the last frame traced (see getStatus())
  // Samples traced by the last frames, as far back as the profiler's GPU times lag (Auto SPP)
  std::array<int, nvutils::ProfilerTimeline::MAX_FRAME_DELAY + 1> m_recentFrameSamples{};

  nvsamples::RollingAverage<float, 100> m_throughputRollingAvg;  // Rolling average of mega-sample-pixels per second (MSPP/s)

  // Adaptive performance targets
  enum class PerformanceTarget
  {
    eInteractive = 0,  // 60 FPS - for real-time interaction
    eBalanced    = 1,  // 30 FPS - good balance of responsiveness and quality
    eQuality     = 2,  // 15 FPS - prioritize quality convergence
    eMaxQuality  = 3,  // 10 FPS - maximum GPU utilization for fastest convergence
    eThroughput  = 4   // Lowest GPU time per sample, frames up to 10 FPS - offline renders (headless default)
  };

  PerformanceTarget    m_performanceTarget{PerformanceTarget::eBalanced};  // Default to balanced for path tracing
  static constexpr int MAX_SAMPLES_PER_PIXEL = 100;  // ptSamples, the samples per frame set by hand
  // Auto SPP's ceiling. Higher than the slider: the controller bounds the frame time, and small or
  // simple images need many samples per frame to keep the GPU busy (headless throughput).
  static constexpr int MAX_ADAPTIVE_SAMPLES_PER_PIXEL = 1024;
  static constexpr int MIN_SAMPLES_PER_PIXEL          = 1;

  double getTargetFrameTimeMs() const
  {
    switch(m_performanceTarget)
    {
      case PerformanceTarget::eInteractive:
        return 1000.0 / 60.0;  // 16.67ms
      case PerformanceTarget::eBalanced:
        return 1000.0 / 30.0;  // 33.33ms
      case PerformanceTarget::eQuality:
        return 1000.0 / 15.0;  // 66.67ms
      case PerformanceTarget::eMaxQuality:
      case PerformanceTarget::eThroughput:  // the longest frame the search may try
        return 1000.0 / 10.0;               // 100ms
      default:
        return 1000.0 / 30.0;
    }
  }

  // One accumulated-image denoiser at a time (OptiX or OIDN): both would denoise the same image, and
  // only one result can be shown. The one turned on last stays on; when both come on together
  // (ImGui.ini, the command line), OIDN does. Called every frame; returns true when the accumulation
  // must restart.
  bool keepOneAccumulationDenoiser(Resources& resources);

  // Which shader the path trace runs right now (see updateOptimalFallback()): for the status bar
  // and the Optimize Shader row.
  enum class ShaderStatus
  {
    eOptimized,    // The scene-optimized build
    eBuilding,     // The all-features build renders while the optimized one is built in the background
    eAllFeatures,  // The all-features build, since Optimize Shader is off
    eFailed,       // The optimized build did not compile; the all-features one stays until a shader reload
  };
  ShaderStatus getShaderStatus(const Resources& resources) const;

  // What the status bar reports about the path trace (see ui_status_bar.hpp).
  struct Denoiser
  {
    const char* name   = nullptr;
    bool        active = false;  // Its image is the one on screen (the others are on, but not showing now)
  };
  struct Status
  {
    ShaderStatus          shader          = ShaderStatus::eAllFeatures;
    int                   samples         = 0;     // Samples per pixel in the image
    int                   maxSamples      = 1;     // The count the accumulation stops at
    int                   samplesPerFrame = 0;     // Traced by the last frame
    float                 msppPerSecond   = 0.0F;  // Mega-sample-pixels per second of wall time, rolling average
    float                 pathTraceMs     = 0.0F;  // GPU time of the path-trace dispatch; 0 while the profiler has none
    std::vector<Denoiser> denoisers;               // Every denoiser that is on; empty for none
    VkExtent2D renderSize = {};  // What the path tracer traces (below the output size when DLSS or OptiX upscales)
    VkExtent2D outputSize = {};  // The viewport image
  };
  Status getStatus(const Resources& resources);

  // The profiler section the path trace dispatch records under, one per technique
  const char* pathTraceTimerName() const
  {
    return m_renderTechnique == RenderTechnique::RayQuery ? "Path Trace (RQ)" : "Path Trace (RTX)";
  }

  // Samples per frame the next frame traces before it ends on a stop: Auto SPP's count, the
  // setting (ptSamples), or 1 when DLSS renders every frame
  int samplesPerFrame() const
  {
    return isDlssEveryFrame() ? 1 : (m_adaptiveSampling ? m_adaptiveSamples : m_pushConst.numSamples);
  }

  // DLSS-RR renders every frame, one sample each. Not with OptiX or OIDN also on: DLSS renders only
  // frame 0, and the frames they take trace the samples Auto SPP or Samples per Frame ask for.
  bool isDlssEveryFrame() const { return isDlssEnabled() && !isAccumulationDenoiserEnabled(); }

  // True when the user has DLSS-RR enabled
  bool isDlssEnabled() const
  {
#if defined(USE_DLSS)
    if(!m_dlss)
      return false;
    const auto s = m_dlss->state();
    return s == Dlss::State::eLoading || s == Dlss::State::eActive;
#else
    return false;
#endif
  }

  // #DLSS - Implementation of the DLSS denoiser (Ray Reconstruction).
#if defined(USE_DLSS)
  std::unique_ptr<Dlss> m_dlss;
  Dlss*                 getDlss() { return m_dlss.get(); }
  const Dlss*           getDlss() const { return m_dlss.get(); }
#endif


  // #OPTIX - Implementation of the OptiX denoiser
#if defined(USE_OPTIX_DENOISER)
  std::unique_ptr<OptiXDenoiser> m_optix;
  OptiXDenoiser*                 getOptiXDenoiser() { return m_optix.get(); }
  const OptiXDenoiser*           getOptiXDenoiser() const { return m_optix.get(); }
#endif

  // #OIDN - Implementation of the vk_oidn denoiser (Open Image Denoise on Vulkan)
#if defined(USE_OIDN_DENOISER)
  std::unique_ptr<OidnDenoiser> m_oidn;
  OidnDenoiser*                 getOidnDenoiser() { return m_oidn.get(); }
  const OidnDenoiser*           getOidnDenoiser() const { return m_oidn.get(); }
#endif


private:
  // VK_KHR_pipeline_executable_properties: log each pipeline build's statistics (register count, spills)
  void logPipelineStatistics(VkPipeline pipeline, const char* label) const;
  bool m_capturePipelineStats{false};

  // What the live shader / pipeline lack for the current settings (see getPendingCompileWork()).
  struct PendingCompileWork
  {
    bool recompile       = false;  // A shader macro changed: needs another shader variant.
    bool stalePipeline   = false;  // Pipelines built with stale specialization constants (SER, DLSS transparency).
    bool missingPipeline = false;  // No pipeline for the selected technique.
    bool any() const { return recompile || stalePipeline || missingPipeline; }
  };
  PendingCompileWork getPendingCompileWork(const Resources& resources);
  bool               prepareFrame(Resources& resources);  // false: skip this frame (async build started)
  void               ensureShadersAndPipelines(Resources& resources);
  void               startAsyncCompile(Resources& resources);
  void               updateStatistics(Resources& resources);
  // Bind the technique's pipeline and launch it over `renderingSize`; the caller times it.
  void bindComputeSets(VkCommandBuffer cmd, Resources& resources) const;  // The scene, environment and sky of a compute pipeline
  void renderRayQuery(VkCommandBuffer cmd, VkExtent2D renderingSize, Resources& resources);
  void renderRayTrace(VkCommandBuffer cmd, VkExtent2D renderingSize, Resources& resources);
  void traceRays(VkCommandBuffer cmd, VkExtent2D renderingSize, Resources& resources);  // The selected technique
  // Find the medium the camera is in (ePtProbeCameraMedium), then push `pushConst` back for the frame.
  void probeCameraMedium(VkCommandBuffer cmd, Resources& resources, const shaderio::PathtracePushConstant& pushConst);
  void denoiseDlss(VkCommandBuffer cmd, Resources& resources);
  // Push this frame's constants; returns what was pushed.
  shaderio::PathtracePushConstant setupPushConstant(VkCommandBuffer cmd, Resources& resources, VkExtent2D renderingSize);
  // Determine if DLSS should actively denoise this frame
  bool getEffectiveDlssEnabled(const Resources& resources) const;
  // A denoiser of the accumulated image (OptiX or OIDN) is on
  bool isAccumulationDenoiserEnabled() const;
  // The accumulation denoiser on this frame, for the DLSS hand-off; nullopt when none is
  std::optional<DenoiserHandoff::Denoiser> handoffDenoiser(const Resources& resources) const;
  // Denoises made so far by OptiX and OIDN together
  uint32_t accumulationDenoiseCount() const;
  // Samples per pixel the DLSS hand-off ends at (its setting, at most Max Samples); 0 without one
  int handoffEnd(const Resources& resources) const;
  // Determine if OptiX should actively denoise this frame
  bool getEffectiveOptixEnabled(const Resources& resources) const;
  // Determine if OIDN should write its guides and denoise this frame
  bool getEffectiveOidnEnabled(const Resources& resources) const;
  void updateDlssPhase(const Resources& resources);  // Top of every frame, before anything asks who denoises it
  // Upscale selection ID and depth from render resolution to display resolution (OptiX 2x mode)
  void upscaleSelectionAndDepth(VkCommandBuffer cmd, Resources& resources);
  // Size m_depthStaging / m_depthCopyBuffer to the G-buffer (no-op unless m_depthViaStaging).
  void updateDepthStaging(VkCommandBuffer cmd, Resources& resources);
  // Copy the path-traced depth from m_depthStaging into the G-buffer depth image.
  void cmdCopyStagedDepth(VkCommandBuffer cmd, Resources& resources);
  // Destroy the pipelines for both Ray Query and Ray Tracing
  void destroyPipelinesLocked();
  // True when the scene's BLAS carry opacity micromaps, so the shader must be built with USE_OMM.
  static bool wantOpacityMicromapShader(const Resources& resources);
  bool        m_skipVariantCache{false};  // Set during reloadShader(); bypasses swapVariant lookup.
};

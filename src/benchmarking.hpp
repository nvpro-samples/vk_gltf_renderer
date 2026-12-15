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

//
// Benchmark controller. Wires the external benchmark script (see
// utils/benchmark/) into the renderer through the nvutils parameter
// registry, and emits human-readable + JSON telemetry for headless runs
// (start/progress/summary) and per-sequence memory snapshots.
//
// The controller owns no renderer state; the application supplies
// Callbacks that perform the actual camera/scene/screenshot mutations.
//

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <vulkan/vulkan_core.h>

#include <nvutils/parameter_registry.hpp>
#include <nvutils/timers.hpp>

// Options driven by the command line and the benchmark script. A single
// instance is owned by the application and shared (by reference) with the
// BenchmarkController so script-driven changes are observed everywhere.
struct BenchmarkOptions
{
  bool                  enabled{false};      // True when running under the benchmark harness
  int                   gltfCameraIndex{0};  // Index of the glTF camera to activate
  std::string           cameraString;  // Free camera "{eye}, {center}, {up}, {fov}, {near, far}"; kept over scene loads
  bool                  fitSceneTrigger{false};    // Pulse: fit camera to scene bounds
  bool                  resetFrameTrigger{false};  // Pulse: reset path-tracer accumulation
  bool                  updateDataTrigger{false};  // Pulse: alias of resetFrame after settings change
  std::filesystem::path screenshotFilename;        // Output path for the next tonemapped-render capture (viewport only)
  std::filesystem::path uiScreenshotFilename;  // Output path for the next full-window capture (UI panels + viewport)
  int                   selectNodeIndex{-1};   // Scene-graph node index to select; < 0 or out-of-range clears selection
  int                   pickNodeIndex{-1};  // Scene-graph node to pick as a viewport click would; < 0 clears selection
  int  selectCameraIndex{-1};               // glTF camera to select (as the Cameras list does); < 0 clears selection
  int  selectLightIndex{-1};                // glTF light to select (as the Lights list does); < 0 clears selection
  int  selectShapeIndex{-1};                // glTF 2.1 shape to select (as the Shapes list does); < 0 clears selection
  bool fitObjectTrigger{false};             // Pulse: fit camera to the selection (Fit Object)
  bool                  captureThumbnailTrigger{false};  // Pulse: capture the viewport as the glTF 2.1 asset.thumbnail
};

//--------------------------------------------------------------------------------------------------
// BenchmarkController - parameter registration, headless timing, and telemetry
//
// Lifetime: created once at startup, kept alive for the whole session.
// registerParameters() must be called before the parameter registry parses
// any script so the benchmark commands are recognized.
//--------------------------------------------------------------------------------------------------
class BenchmarkController
{
public:
  // Renderer-side hooks invoked from the script-driven parameter callbacks.
  // Any callback may be left empty; the controller will silently skip it.
  struct Callbacks
  {
    std::function<void(int)>                applyGltfCamera;             // Apply glTF camera by index
    std::function<void(const std::string&)> applyCameraString;           // Apply a camera string (see BenchmarkOptions)
    std::function<void()>                   fitScene;                    // Fit camera to scene bounds
    std::function<void()>                   resetFrame;                  // Reset path-tracer accumulation
    std::function<void(const std::filesystem::path&)> saveScreenshot;    // Save tonemapped render (viewport only)
    std::function<void(const std::filesystem::path&)> saveUiScreenshot;  // Save full composited window (UI + viewport)
    std::function<void(int)> selectSceneNode;    // Select a scene-graph node by index (drives Inspector/Scene Browser)
    std::function<void(int)> pickSceneNode;      // Pick a scene-graph node's first render node, as a viewport click
    std::function<void(int)> selectSceneCamera;  // Select a glTF camera by index, as the Cameras list does
    std::function<void(int)> selectSceneLight;   // Select a glTF light by index, as the Lights list does
    std::function<void(int)> selectSceneShape;   // Select a glTF 2.1 shape by index, as the Shapes list does
    std::function<void()>    fitObject;          // Fit the camera to the selection (Ctrl+F)
    std::function<void()>    captureThumbnail;   // Asset Info > Capture: the viewport becomes asset.thumbnail
  };

  // Snapshot of the headless run configuration, passed to every timing call.
  // Cheap to copy and intentionally free of renderer types.
  struct HeadlessFrameInfo
  {
    uint32_t   totalFrames{0};  // Frames the headless run will render
    int        maxSamples{0};   // Path-tracer accumulation cap, samples per pixel
    int        ptSamples{1};    // Samples per pixel per frame (setting; adaptive sampling may vary it)
    int        samples{0};      // Samples per pixel the accumulated image holds now
    VkExtent2D imageSize{};     // Render target resolution
  };

  // One row of memory usage at a benchmark sequence boundary. Bytes are
  // raw counts as reported by the GPU memory tracker; the consumer is
  // responsible for any unit conversion.
  struct MemorySample
  {
    std::string category;            // Human-readable category (e.g. "Geometry", "Images")
    uint64_t    hostUsed{0};         // Host-visible bytes currently in use
    uint64_t    deviceUsed{0};       // Device-local bytes currently in use
    uint64_t    deviceAllocated{0};  // Device-local bytes reserved (>= used)
  };

  explicit BenchmarkController(BenchmarkOptions& options);

  // Register all benchmark-script-driven parameters with the registry and
  // store the renderer callbacks they will invoke.
  void registerParameters(nvutils::ParameterRegistry* parameterRegistry, Callbacks callbacks);

  // Camera string set by --cameraString / the script / MCP; empty when unset.
  [[nodiscard]] const std::string& cameraString() const { return m_options.cameraString; }

  // True when the application is running under the benchmark harness.
  [[nodiscard]] bool isBenchmarkMode() const { return m_options.enabled; }

  // Raise maxSamples to headlessFrames x samplesPerFrame so path-tracer accumulation
  // keeps refining for the whole capture. Logs a warning when it changes.
  static void alignMaxSamplesForHeadless(int& maxSamples, uint32_t headlessFrames, int samplesPerFrame);

  // Begin / update / finalize wall-clock timing for a headless run.
  // beginHeadlessTimingIfNeeded() is idempotent within a single run, and
  // update/summary become no-ops once finishHeadlessTiming() is called.
  void beginHeadlessTimingIfNeeded(bool isHeadless, const HeadlessFrameInfo& info);
  void updateHeadlessProgressIfNeeded(const HeadlessFrameInfo& info);
  void logHeadlessSummary(const HeadlessFrameInfo& info);
  void finishHeadlessTiming();

  // Emit a memory snapshot for the current benchmark sequence. The internal
  // sequence id is incremented on each call so downstream tools can join
  // memory records with the corresponding timing/screenshot records.
  void emitSequenceMemory(const std::vector<MemorySample>& samples);

private:
  // Throttling for headless progress logs: emit at most every N frames or
  // every kHeadlessLogMinIntervalMs of wall time, whichever comes first.
  static constexpr uint32_t kHeadlessLogEveryNFrames  = 50;
  static constexpr double   kHeadlessLogMinIntervalMs = 5000.0;
  static constexpr uint32_t kHeadlessWarmupFrames     = 1;

  BenchmarkOptions&         m_options;                              // Shared with the application
  Callbacks                 m_callbacks;                            // Renderer hooks (may be empty)
  nvutils::PerformanceTimer m_headlessWallTimer;                    // Wall-clock for the active headless run
  nvutils::PerformanceTimer m_headlessMeasuredTimer;                // Wall-clock after warmup frames
  bool                      m_headlessTimingActive{false};          // Guard for begin/update/summary calls
  bool                      m_headlessMeasuredTimingActive{false};  // True once warmup is complete
  uint32_t                  m_headlessFramesDone{0};                // Frames completed in the active run
  uint32_t                  m_headlessMeasuredStartFrame{0};        // Completed frames excluded from measured timing
  int                       m_headlessMeasuredStartSamples{0};      // Samples per pixel accumulated during the warmup
  double                    m_headlessLastProgressLogMs{0.0};       // Wall time of the last progress log
  int                       m_sequenceId{0};                        // Auto-incremented per emitSequenceMemory() call
};

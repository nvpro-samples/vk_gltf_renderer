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

#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <vulkan/vulkan_core.h>
#include <glm/glm.hpp>

#include <nvapp/application.hpp>
#include <nvapp/imgui_texture.hpp>
#include <nvgui/camera.hpp>
#include <nvshaders_host/tonemapper.hpp>
#include <nvslang/slang.hpp>
#include <nvvk/descriptors.hpp>
#include <nvvk/render_target.hpp>
#include <nvvk/hdr_ibl.hpp>
#include <nvvk/ray_picker.hpp>
#include <nvvk/resource_allocator.hpp>
#include <nvvk/semaphore.hpp>
#include "settings_registry.hpp"
#include "gltf_scene.hpp"
#include "gltf_scene_rtx.hpp"
#include "gltf_scene_vk.hpp"
#include <nvvk/profiler_vk.hpp>
#include "nvutils/parameter_parser.hpp"
#include "nvutils/parameter_registry.hpp"
#include "nvutils/parameter_sequencer.hpp"

// Shader Input/Output
#include "shaders/shaderio.h"  // Shared between host and device

#include "benchmarking.hpp"
#include "renderer_pathtracer.hpp"
#include "renderer_rasterizer.hpp"
#include "resources.hpp"
#include "renderer_silhouette.hpp"
#include "env_baker.hpp"
#include "sky_bruneton.hpp"
#include "sky_sun.hpp"
#include "ui_environment.hpp"
#include "ui_help.hpp"
#include "gltf_environment_sky.hpp"
#include "hover_picker.hpp"
#include "camera_controls.hpp"
#include "ui_busy_window.hpp"
#include "ui_commands.hpp"
#include "ui_render_image.hpp"
#include "ui_scene_browser.hpp"
#include "ui_inspector.hpp"
#include "ui_presentation_mode.hpp"
#include "ui_thumbnail_cache.hpp"
#include "ui_toast.hpp"
#include "gizmo_node_icons.hpp"
#include "scene_selection.hpp"
#include "gizmo_visuals_vk.hpp"
#include "timeline_pipeline.hpp"
#include "undo_redo.hpp"
#ifdef USE_AGENTIC
#include "agentic.hpp"
#endif

#ifdef USE_NVMCP
/// A clean timing series for one GPU profiler timer, gathered over a controlled window.
/// Times are milliseconds. Compare runs on `median`; see src/mcp_timing.cpp.
struct TimerMeasurement
{
  std::string timer{};
  size_t      samples{0};
  double      mean{0.0};
  double      median{0.0};
  double      standardDeviation{0.0};
  double      minimum{0.0};
  double      maximum{0.0};
  std::string error{};

  [[nodiscard]] static TimerMeasurement failure(std::string message) { return {.error = std::move(message)}; }
};
#endif

class GltfRenderer : public nvapp::IAppElement
{
public:
  GltfRenderer(nvutils::ParameterRegistry* parameterReg, const nvutils::ParameterParser* parameterParser, BenchmarkOptions& benchmarkOptions);
  ~GltfRenderer() override = default;

  /// Emits parseable BENCHMARK_ADV memory block (called from ParameterSequencer post-callback).
  void benchmarkAdvance(const nvutils::ParameterSequencer::State& state);

  /// Load a scene from disk into `m_resources.scene`. Returns true only if a new scene was
  /// actually installed; returns false on any failure (empty path, findFile miss, OBJ parse
  /// error, glTF load error) and leaves the current scene pointer in place. Does *not* tear
  /// down previously-loaded derived state (sceneRtx BLAS/TLAS, sceneGpu buffers, undo stack,
  /// thumbnails, rasterizer recorded cmd, ...): callers that replace an existing scene at
  /// runtime must tear down first, see `loadSceneFile` and `onFileDrop`. Startup in `main.cpp`
  /// runs before any scene exists and can call this directly.
  bool createScene(const std::filesystem::path& sceneFilename);
  // Ensure an editable Scene exists (wired to the UI, no GPU build) so add/import can run from nothing.
  void ensureEmptyScene();
  void createSceneFromDescriptor(const std::filesystem::path& descriptorPath);
  void createHDR(const std::filesystem::path& hdrFilename);
  // The environment onAttach() builds, so start-up pays for one HdrEnvDome::create (pipelines + prefilter)
  // instead of a dummy followed by the real file. Empty keeps the dummy. Call before attaching.
  void setStartupHdr(const std::filesystem::path& hdrFilename) { m_startupHdr = hdrFilename; }
  void onMergeScene(const std::filesystem::path& filename);
  void replaceSceneAsync(const std::filesystem::path& filename);
  void onReferenceScene(const std::filesystem::path& filename);
  // Shared worker for merge (embed) and reference (glTF 2.1 external asset) imports.
  void addSceneFromFile(const std::filesystem::path& filename, bool asReference);
  /// Full GPU rebuild (textures + geometry + AS). Only uploads GPU data; CPU side must already be
  /// parsed (`mergeScene`, `parseScene`, etc., depending on how the model was changed).
  void                                        rebuildVulkanSceneFull();
  std::shared_ptr<nvutils::CameraManipulator> getCameraManipulator() { return m_cameraManip; }
  void                                        registerRecentFilesHandler();
  void                                        setDlssHardwareAvailability(bool rrAvailable, bool srAvailable);
  void                                        setSerAvailable(bool available);
  void                                        setBackgroundOptimalShader(bool enable);
  void                                        setCompileInline(bool enable);
  void                                        setDlssHold(bool enable);
  void                                        setDeviceExtensions(std::vector<std::string> extensions);
  void                                        setOpacityMicromapAvailable(bool hardware, bool enabled);
#ifdef USE_AGENTIC
  /// Override the optional Agentic bridge root (from --agenticBridgeRoot). Applied
  /// to the controller once it is initialized in onAttach.
  void setAgenticBridgeRoot(const std::filesystem::path& root);
#endif
  /// Unless --ptMaxSamples was given, raises the cap so the accumulation covers the full headless run (--frames).
  void alignMaxSamplesForHeadless(uint32_t headlessFrames);
  // Headless runs render still images: unless --animPlay was given, animations don't play, since
  // advancing them resets the path tracer's accumulation every frame.
  void applyHeadlessDefaults();

  /// Presentation mode (F11, View > Presentation Mode, --presentationMode): see ui_presentation_mode.hpp.
  /// Registers a panel owned by another application element, so presentation mode hides it too.
  void addPresentationWindow(std::function<bool()> isVisible, std::function<void(bool)> setVisible);
  /// Leave presentation mode now, restoring the panels and the window. main() calls this before
  /// Application::deinit(), which persists the window geometry and the ImGui.ini.
  void exitPresentationMode();

  /// Drain the queue, recompile the active renderer's shaders, and reset accumulation.
  /// Application thread only: it destroys and recreates live pipelines.
  bool reloadShaders();  // false: the from-file compile failed and the embedded SPIR-V is now running

  /// Mirror Resources::sunDirection back into sunAzimuth/sunElevation after the sky UI moves it.

  /// Drive the shared sun from azimuth/elevation in degrees -- the inverse of syncSunAngles().

  /// Find the light the scene marks as the sky's sun and adopt its direction, or report that
  /// there is none. Runs at the frame top, so moving that light -- gizmo, inspector, animation --
  /// carries the sky with it.
  ///
  /// Only a *marked* light qualifies. An ordinary directional light is an ordinary light: the
  /// specification's model is that the sky is a medium and suns are lights, but nothing in a bare
  /// directional light says which one a sky should scatter.

  /// Where an authored sky arrived from. It decides exactly one thing: whether an explicit
  /// `--envSystem` outranks the sky's own type.
  ///
  /// It does for a scene, because the flag is a statement about the run and the scene arrives as
  /// part of it. It does not for a preset the user loads by hand at runtime, because that *is* the
  /// statement, and a flag from start-up has no business overruling it.
  enum class SkySource
  {
    eScene,
    ePreset
  };

  /// Push an authored sky into the live settings, and mark the environment for a re-bake.
  /// `uriBase` is the directory of the file that carried the sky -- the glTF or the `.sky.json` --
  /// which is what a panorama's relative URI was written against.
  void applySkyDescriptor(const SkyDescriptor& sky, SkySource source, const std::filesystem::path& uriBase);

  /// The live settings as an authored sky, ready to serialize.
  ///
  /// nullopt when there is nothing to write: the active environment is not an OMI type (the
  /// physical Sky is, None is not) *and* no scene sky was loaded to re-emit. `destination` is only
  /// used to make a panorama's URI relative to where the file is going.
  [[nodiscard]] EnvironmentState skyDescriptorFromSettings(const std::filesystem::path& destination) const;

  /// Write the current sky to a `.sky.json`, and read one back. False / no-op on failure, having
  /// logged it.
  ///
  /// The sun angle travels with the sky -- see sky_preset.hpp -- and a loaded one is aimed through
  /// SkySun::aim(), so a scene whose sun is a marked light records the move on the undo stack like
  /// any other transform.
  bool saveSkyPreset(const std::filesystem::path& path) const;
  bool loadSkyPreset(const std::filesystem::path& path);

  /// The start-up `--scenefile` of an interactive run, loaded at the first frame top on the worker
  /// thread behind the busy indicator, so the window and UI show up while the scene loads.
  void queueStartupScene(const std::filesystem::path& filename) { m_pendingOpenScene = filename; }

  /// The start-up `--loadSkyPreset` / `--saveSkyPreset`, applied at the first frame top rather than
  /// now: the ini restore and the scene's authored sky both land there, and either would otherwise
  /// overwrite a preset applied before them. Load runs before save, so a run can do both.
  void queueStartupSkyPresets(const std::filesystem::path& load, const std::filesystem::path& save);

  /// Report an environment edit: preview it this frame, commit once the edits stop.
  ///
  /// The preview skips the alias rebuild, the PDF write and (on the path-tracing path) the
  /// prefilter refresh. Skipping the PDF write leaves the image's PDF at zero, so while a preview is
  /// showing the path tracer lights the environment by BSDF sampling alone -- see
  /// EnvBaker::preview.
  ///
  /// The commit is owed rather than immediate, and onRender pays it on the first frame that asks
  /// for no preview. "The edits stopped" is deliberately not "ImGui has no active item": the sun
  /// also moves from the transform gizmo on its light, from an animation and from an MCP
  /// parameter write, none of which ImGui knows about.
  ///
  /// A no-op while a full rebuild is already pending: that rebuild reads the current settings, so
  /// a preview would only add a second commit behind it.
  void requestEnvironmentPreview()
  {
    if(m_envBakeDirty)
      return;
    m_envPreviewPending = true;
    m_envCommitOwed     = true;
  }

  /// Refresh the value the Firefly Clamp's Auto uses from the current environment, and record which environment that was.
  ///
  /// Every site that wants to recalibrate goes through here, so the "what was it calibrated for"
  /// bookkeeping cannot drift from the value itself -- switching sky -> HDR -> sky has to
  /// recalibrate, and it only does if each hop updates both. Off and User clamps are not touched.
  void calibrateFireflyClamp();

  /// Illuminance of the sun *above* the atmosphere, in the units the renderer works in.
  ///
  /// Deliberately unattenuated. Two callers want exactly that and for the same reason: it is the
  /// property of the star rather than of this moment, so it does not change as the sun sets.
  [[nodiscard]] glm::vec3 skySunIlluminanceAboveAtmosphere() const;

  /// Height above the planet's surface, in km, that aerial perspective puts the eye at.
  ///
  /// Not the sky's observer altitude, and deliberately so. That one is fixed because a moving
  /// observer would invalidate the baked image every frame; this one is evaluated per pixel and has
  /// no image to invalidate, so it can afford to be true. It has to be: aerial perspective places
  /// the scene *relative* to the eye, so an eye 300 m up with a camera two kilometres above the
  /// terrain puts the whole landscape under the ground, where the lookup degenerates and the haze
  /// stops at the horizon line.
  ///
  /// So the scene's lowest point is placed at the observer altitude and the eye goes wherever the
  /// camera stands above it. Y-up, like everything else the sky does.
  [[nodiscard]] float aerialPerspectiveEyeAltitudeKm() const;

  /// Mark the baked lighting environment stale. Cheap and safe to call from a parameter callback
  /// or an ImGui handler: the bake itself runs on the application thread at the top of the next
  /// frame, because it submits and waits on the queue.
  void onEnvironmentChanged() { m_envBakeDirty = true; }

  /// The active renderer changed. A baked sky committed under the path tracer skipped the prefilter,
  /// so the rasterizer arriving would light from cubemaps of an older environment.
  void onRenderSystemChanged()
  {
    if(m_resources.settings.renderSystem == RenderingMode::eRasterizer && isBakedEnvironment(m_resources.settings.envSystem))
      onEnvironmentChanged();
    resetFrame();
  }

  /// Copy the current sky settings into EnvBaker. Cheap and safe mid-frame, so both the preview
  /// and the commit call it; the resolution is not part of it, since changing that reallocates.
  void updateBakerParameters();

  /// Re-run EnvBaker against the current settings and rebind the shared environment. Application
  /// thread only. No-op unless the active envSystem is a baked one.
  void refreshBakedEnvironment();

  /// The physical sky's atmosphere: the Earth defaults with the panel's settings laid over them.
  /// One builder, for the same reason buildSkyOmiParameters() is one: the LUT
  /// precompute and the bake must never disagree about which atmosphere they are describing.
  shaderio::SkyAtmosphereParameters buildAtmosphereParameters() const;

  /// The authored sky parameters as the shaders see them, built from the current settings plus the
  /// scene's sun. One builder feeds both consumers -- the bake (lighting field, sun excluded) and
  /// the per-ray background (sun included) -- so the two can never disagree about the same sky.
  shaderio::SkyOmiParameters buildSkyOmiParameters() const;

  /// Resources::sunDirection, which is world space, expressed in the environment's own frame --
  /// the frame the lat-long image and the analytic sky are evaluated in, turned by envRotation.
  /// Everything that places the sun *in the sky* (the bake, the gradient's glow and disk) wants
  /// this; everything that lights the scene with it wants the world-space direction.
  [[nodiscard]] glm::vec3 sunInEnvironmentFrame() const;

  /// Settings::envRotation was edited: north moved, so a sky's sun is placed again from Time of Day.
  void onEnvironmentRotated();

  /// Illuminance of the gradient sky's sun, before `envIntensity`.
  ///
  /// Unlike the physical sky's, it is not measured: `sunColor` says what the disk is drawn in, not
  /// how bright it is, so this scales the sun against the dome it sits under. Three callers need
  /// the same answer -- the frame the renderer lights, the file a save writes, and the firefly
  /// clamp -- which is why it is one function.
  [[nodiscard]] glm::vec3 gradientSunIlluminance() const;

  /// Frame-top consumer of onEnvironmentChanged(). Called from onUIRender, not onRender: it waits
  /// on the device and rewrites descriptors, which is unsafe mid-command-buffer.
  void applyPendingEnvironmentRefresh();

  /// Parse the sky a freshly loaded scene authors, if it has one, and queue it for the next frame
  /// top. Does not touch settings directly -- see applyPendingAuthoredSky for why.
  void applyEnvironmentSkyFromScene();

  /// Apply the queued authored sky to the live settings. Runs after the ini restore so that glTF
  /// wins over ini; scenes without the extension leave the settings untouched.
  void applyPendingAuthoredSky();

  /// Apply the presets queued by queueStartupSkyPresets(). Runs right after applyPendingAuthoredSky.
  void applyPendingSkyPresets();

  /// URI to record for an environment image on save: relative to the glTF when the image lives
  /// under it, absolute otherwise.
  std::string relativeUriForSave(const std::filesystem::path& asset, const std::filesystem::path& destination) const;

  /// Pre-save hook body: write the current sky into the model being serialized, or strip any
  /// stale extension when the save toggle is off.
  void writeEnvironmentSky(tinygltf::Model& outModel, const std::filesystem::path& destination) const;

  /// Write, update, or remove the directional light that carries the sky's sun, so a saved sky is
  /// complete for a renderer that only reads the extension. Marked, so a reload identifies it and
  /// a later save manages the same one instead of adding another.
  void writeSkySunLight(tinygltf::Model& outModel) const;

  /// Load an environment map / scene by path; these back --hdrfile / --scenefile, which load on
  /// change. False if the file does not exist or the renderer is not attached yet (the start-up
  /// parse, where main() does the load itself). Application thread only.
  [[nodiscard]] bool loadHdrEnvironment(const std::filesystem::path& filename);
  [[nodiscard]] bool loadSceneFile(const std::filesystem::path& filename);

  /// Write the current scene to `filename`; backs --savefile, so it is reachable from the command
  /// line, a benchmark sequence and nvpro_set_parameters through the same single registration the
  /// load parameters use. Application thread only: it reads scene and model state.
  bool save(const std::filesystem::path& filename, bool selfContained = false);

  // The interactive save: when writing would change the glTF version (a 2.0 scene that now uses 2.1
  // content), asks first with a dialog offering "Save as 2.1" or Cancel; otherwise saves at once.
  // Scripted saves (--savefile) call save() directly and only log a warning.
  void requestSave(const std::filesystem::path& filename, bool selfContained = false);

#ifdef USE_NVMCP
  /// Automation surface for the optional MCP endpoint (src/mcp_timing.cpp), which is where both
  /// of these are defined. Thread-safe: they only read the profiler's mutex-guarded snapshots.
  [[nodiscard]] std::vector<std::string> profilerTimerNames() const;
  /// Blocks for `warmup + frames` rendered frames, so it must be called off the application
  /// thread -- that is the thread producing the frames it waits on.
  [[nodiscard]] TimerMeasurement measureTimer(const std::string& name, int warmup, int frames) const;
#endif

private:
  void onAttach(nvapp::Application* app) override;
  void onDetach() override;
  void onFileDrop(const std::filesystem::path& filename) override;
  void onLastHeadlessFrame() override;
  void onRender(VkCommandBuffer cmd) override;
  void onPostRender() override;
  void onResize(VkCommandBuffer cmd, const VkExtent2D& size) override;
  void onUIMenu() override;
  void onUIRender() override;

  bool updateFrameCounter();

  void clearGbuffer(VkCommandBuffer cmd);
  void cleanupScene();  // Helper to cleanup current scene
  void rebuildSceneFromModel();  // Rebuild Vulkan scene after modifying the glTF model in-place (preserves textures); clears undo
  void rebuildSceneGeometry();  // Geometry-only rebuild (preserves textures); does NOT clear undo (used by undoable geometry edits)
  void reconcileGeometryIfNeeded();  // Rebuild geometry when GPU buffers are behind the render-primitive count (e.g. added primitive)
  void applyPendingTextureRebuild();  // Consume DirtyFlags::texturesChanged at frame top: full texture rebuild + cache refresh
  void applyPendingTextureTailSync();  // Consume DirtyFlags::texturesTailChanged at frame top: incremental append/remove of tail textures
  void applyPendingImageReplace();  // Consume DirtyFlags::thumbnailReplaced at frame top: reload an unused image (the thumbnail), no reset
  void applyPendingSamplerUpdate();  // Consume DirtyFlags::samplers at frame top: in-place VkSampler update, no image touch
  void refreshCpuSceneGraphFromModel();
  void rebuildVulkanSceneInternal(nvvkgltf::SceneGpu::RebuildMode mode);  // GPU upload + AS; CPU scene must already be parsed
  bool compileShaders();
  void createDescriptorSets();
  void createResourceBuffers();
  void createVulkanScene();
  void finalizeSceneSetup(const std::filesystem::path& filename);  // Shared GPU build + UI wiring after a load
  void wireSceneToUi();                                            // Wire current scene into browser/inspector panels
  void buildAccelerationStructures();                              // Helper for BLAS/TLAS building
  void enqueueCompactedBlasPass();              // Static scenes: one BLAS pass, compacted, then the next
  void enqueueTopLevelAccelerationStructure();  // Last load work: the TLAS, then staging release
  void destroyResources();
  void resetFrame();
  void handleSelectionEvent(const SceneSelection::Event& event);  // SceneSelection callback, set in the constructor
  void selectSceneNodeFromScript(int nodeIndex);                  // Script-driven selection (Inspector/Scene Browser)
  void clearScriptSelection();  // Script-driven clear: the selection, the render-node set and the accumulation
  // Script-driven *ray-pick* selection (--pickNode, `pickrendernode`): selects the given glTF node's
  // first render primitive the same way a real 3D-viewport click would - unlike
  // selectSceneNodeFromScript() above, this supplies finite (camera-eye/node-position) selectionPoint/
  // selectionRayOrigin values, so KHR_interactivity event/onSelect's ray-info output sockets can be
  // exercised end-to-end without an actual mouse click.
  void pickSceneNodeFromScript(int nodeIndex);
  void silhouette(VkCommandBuffer cmd);
  bool tonemap(VkCommandBuffer cmd);
  bool runTonemapPass(VkCommandBuffer cmd, bool skipBeautifiedOverlay);
  void renderVisualHelpers(VkCommandBuffer cmd);
#if defined(USE_DLSS)
  Dlss*       activeDlss();
  const Dlss* activeDlss() const;
#endif

  bool dlssGuideRequired() const;  // True when the path tracer currently needs DLSS/OptiX/OIDN guide-buffer capture code.
  float sceneLightPeak() const;    // Brightest emitter radiance + largest directional illuminance, from SceneVk (O(1))
  void  followSceneLightPeak();    // Per frame, two float compares: refreshes Auto on a light or HDR intensity change
  float defaultFireflyClamp() const;  // The value Auto uses: HDR integral x intensity + lights, else a fixed baseline.
  void  updateGizmoAttachment();
  bool  updateTextures();
  // Write a contiguous range of scene texture / sampler descriptors (eTextures / eSamplers). updateTextures()
  // writes the whole set; applyPendingTextureTailSync() writes only the newly appended slots.
  bool writeTextureDescriptorRange(uint32_t firstTexture, uint32_t textureCount, uint32_t firstSampler, uint32_t samplerCount);
  void updateHdrImages();

  bool updateSceneChanges(VkCommandBuffer cmd);
  bool updateAnimation(VkCommandBuffer cmd);
  // Shared downstream GPU reconciliation after CPU-side animation-channel evaluation dirtied the
  // model (world matrices, GPU sync, morph/skin compute, BLAS/TLAS update, dirty-flag clear) - the
  // common tail of updateAnimation() (UI-driven single clip) and updateInteractivityGraphs()
  // (KHR_interactivity-driven, possibly several clips at once via animation/start).
  void reconcileAnimationGpuState(VkCommandBuffer cmd);
  // KHR_interactivity: ticks the scene's default behavior graph instance, then applies any
  // animation/start-driven pose changes it computed this tick (via reconcileAnimationGpuState()).
  // pointer/set's glTF-model writes flow through Scene::markNodeDirty/markMaterialDirty and are
  // picked up by the dirty-flags path in updateSceneChanges() right after this call, same as before.
  bool updateInteractivityGraphs(VkCommandBuffer cmd);
  // Polls m_hoverPicker for a completed G-buffer readback and, on a change, notifies the scene's
  // interactivity graph (Scene::notifyNodeHoverChanged) - called once per frame, before
  // updateInteractivityGraphs() so a hover transition this frame feeds this same frame's tick.
  void updateHoverState();
  // Script-driven hover for UI scenario tests: calls the exact same notification path
  // updateHoverState() uses for real cursor input, bypassing the async GPU readback for determinism.
  void hoverSceneNodeFromScript(int nodeIndex);
  // UI-phase capture of cursor-over-viewport state; see the member fields' comments.
  void updateHoverCursorPosition();

  // Polls m_pendingClickResult's frame semaphore and, once signaled, calls m_rayPicker.getResult()
  // and applies it via applyClickPickResult() - called once per frame, next to updateHoverState().
  void updateClickPickState();
  // Same for the camera anchor pick: answers m_cameraManip->resolveAnchor() once its frame has signaled.
  void updateAnchorPickState();
  // AnchorCameraManipulator::AnchorRequest - queues m_pendingAnchorPick for the next onRender().
  bool requestAnchorPick(const glm::dvec2& screenPos);
  // Applies a completed ray-pick result: selection (and, on a double click, camera recenter) -
  // the exact logic mouseClickedInViewport() used to run inline, now one to two frames removed
  // from the click itself (see m_pendingClickPick's comment for why).
  void applyClickPickResult(const nvvk::RayPicker::PickResult& pickResult, bool isDoubleClick);

  // Headless / scripted benchmark (shared automation paths)
  [[nodiscard]] bool                             isBenchmarkMode() const;
  [[nodiscard]] bool                             isHeadlessMode() const;
  [[nodiscard]] bool                             isAutomatedRun() const;
  BenchmarkController::HeadlessFrameInfo         benchmarkFrameInfo() const;
  std::vector<BenchmarkController::MemorySample> benchmarkMemorySamples() const;
  void                                           saveHeadlessOutputImage();
  VkResult saveViewportImage(const std::filesystem::path& filename);  // .hdr: linear render, else tonemapped
  // File > Save Image: set by the menu, which runs before the frame renders; onPostRender saves the frame, drawn
  // without the glyphs of the lights and cameras.
  std::filesystem::path m_viewportSavePending{};
  // Asset Info > Capture thumbnail: like m_viewportSavePending, taken after the next frame, drawn without the glyphs.
  bool                  m_thumbnailCapturePending = false;
  void                  captureThumbnail();  // viewport -> scaled, encoded -> the asset's thumbnail, as one undo step
  std::filesystem::path headlessOutputPathOrDefault() const;
  void                  logDenoiserTimings() const;  // DENOISER_TIMING lines (headless)
  // --outputSamples: the samples per pixel of the image shown, and which one it is (DisplayBuffer)
  int displayedImageSamples(DisplayBuffer& source) const;
  void refreshSampleTargets();  // Before the frame renders: parses the counts, and hands them to the path tracer as stops
  void updateSampleCaptures();  // After the frame is recorded: schedules a save when a requested count is reached

  // updateSceneChanges phase helpers (keep main function readable)
  void updateSceneChanges_BlasRebuild(const nvvkgltf::Scene::DirtyFlags& df);
  void updateSceneChanges_NodeTransforms(VkCommandBuffer cmd, nvvkgltf::Scene* scene, const nvvkgltf::Scene::DirtyFlags& df);
  uint32_t updateSceneChanges_SyncGpuBuffers(VkCommandBuffer cmd, nvvkgltf::Scene* scene);
  void     updateSceneChanges_TlasUpdate(VkCommandBuffer cmd, nvvkgltf::Scene* scene);
  void     markGpuTransformStaleAfterCpuSync(const nvvkgltf::Scene& scene);
  void     updateSceneChanges_RasterizerInvalidate(bool renderNodeOrNodeDirty);
  void     updateSceneChanges_TangentUpload(VkCommandBuffer cmd, nvvkgltf::Scene* scene, bool& changed);
  void     updateSceneChanges_Finalize(VkCommandBuffer cmd, bool changed, bool stagingFlushed, nvvkgltf::Scene* scene);

  // UI
  void renderUI();
  void renderBenchmarkViewport();  // Minimal fullscreen image (benchmark mode)
  void registerCommands();         // The menu, toolbar and keyboard commands (m_commands), once at attach
  bool hasValidScene();
  int  selectedNodeIndex();  // The node of a node or primitive selection, or -1
  bool selectIconAt(const ImVec2& imageOrigin, const ImVec2& imageSize, const ImVec2& mousePos);  // A click on a glyph selects its node
  int  framingNodeIndex();  // The node Fit Object frames: a node, primitive, camera or light selection's node, or -1
  void fitCamera(bool wholeScene);
  void renderMenu();
  void renderFileMenu(std::filesystem::path& sceneToLoadFilename);
  void renderViewMenu();
  void renderWindowsMenu();
  // Windows > Reset UI Layout / Reset All to Default. Both are deferred to the top of the next UI
  // pass (m_pendingResetLayout / m_pendingResetSettings) so the rebuild does not run while the menu
  // bar is mid-submission, and so the panels pick the new state up before they are submitted.
  void applyPendingResets();
  // F11 / Esc / --presentationMode: bring PresentationMode in line with the request. Top of the UI pass.
  void updatePresentationMode();
  void renderEditMenu();
  void renderCreateMenu();  // "Create" menu: add procedural primitives (enabled whenever a scene exists)
  void renderToolsMenu(bool validScene);
  void renderDebugMenu();
  void onUndoRedo();
  void renderMenuToolbarAndGizmos();
  void renderMemoryStatistics();
  void renderTonemapperWindow();
  void renderStatisticsWindow();
  void addToRecentFiles(const std::filesystem::path& filePath, int historySize = 20);
  void removeFromRecentFiles(const std::filesystem::path& filePath);
  void mouseClickedInViewport();
  // False until the first scene has been wired into the panels (see wireSceneToUi)
  bool m_uiWired{false};
  // The bar over the viewport while a texture is isolated: its name, the channel shown, and a way out.
  void renderTextureIsolateBar(const ImVec2& imageTopLeft, const ImVec2& imageSize);
  // Where that bar was drawn last frame (empty when hidden), so a click on it is not also a viewport pick.
  ImVec2 m_isolateBarMin{0.0F, 0.0F};
  ImVec2 m_isolateBarMax{0.0F, 0.0F};
  // True when the current scene has a KHR_interactivity graph and it's actively ticking - the
  // shared gate for every place viewport click behavior changes while a graph is playing (see
  // docs/interactivity.md's design notes): skipping the click-to-deselect toggle
  // (updateSelectionFromPick) and skipping the single/double-click debounce (mouseClickedInViewport).
  bool isInteractivityPlaying() const;
  // `selectionPoint`/`selectionRayOrigin` (global space) are the real ray-pick hit point/origin -
  // default NaN for callers with no ray (e.g. script-driven test commands), matching the
  // spec-sanctioned "no ray info" fallback (see SceneSelection::Event's doc comment).
  void          updateSelectionFromPick(int              renderNodeIdx,
                                        const glm::vec3& selectionPoint = glm::vec3(std::numeric_limits<float>::quiet_NaN()),
                                        const glm::vec3& selectionRayOrigin = glm::vec3(std::numeric_limits<float>::quiet_NaN()));
  nvutils::Bbox getRenderNodeBbox(int renderNodeIndex);
  nvutils::Bbox getRenderNodesBbox(const std::unordered_set<int>& renderNodeIndices);
  void          windowTitle();
  void          applyGltfCamera(int cameraIndex);
  void          addGltfCamerasToBookmarks();
  void          followGltfCamera();       // per frame, after the animation: viewport tracks the camera node
  void          endFollowOnNavigation();  // called by followGltfCamera(): navigation ends the follow
  void          applyCameraString(const std::string& text);
  void          setGltfCameraFromView(int cameraIndex);
  [[nodiscard]] nvvkgltf::RenderCamera currentView() const;  // the viewport camera, as a glTF camera description
  void                                 loadHdrFileDialog();
  /// The `.sky.json` pickers behind the Environment panel's two preset buttons.
  void loadSkyPresetDialog();
  void saveSkyPresetDialog();

  // Opens an image file dialog for the inspector's "Load from file" texture action. Returns the chosen
  // path, or an empty path if cancelled.
  std::filesystem::path pickImageFile();

  // Resolve a glTF texture / image index to a bounded ImGui thumbnail (0 if not resident). Handed to
  // the inspector and scene browser so their panels can show thumbnails without knowing about the GPU.
  ImTextureID thumbnailForTexture(int textureIndex);
  ImTextureID thumbnailForImage(int imageIndex);

  // Push a transient notification to the on-screen toast overlay (isError = red). Wired into the
  // inspector / scene browser so their edit actions can surface failures beyond the log.
  void notify(const std::string& message, bool isError);

  // Recent files management
  std::vector<std::filesystem::path> m_recentFiles;

  // Optional Agentic bridge controller (HDRI from prompt, image-to-image
  // beautify). All state, polling, Vulkan upload of the beautified image, and
  // adapter-heartbeat tracking live in agentic::Controller; renderAgenticWindow
  // in ui_agentic.cpp drives the UI. Compiled only when USE_AGENTIC is defined.
#ifdef USE_AGENTIC
  agentic::Controller   m_agentic;
  std::filesystem::path m_agenticBridgeRootOverride;  // from --agenticBridgeRoot; applied after m_agentic.init()
#endif

  // File dialog directories
  std::filesystem::path m_lastSceneDirectory;
  std::filesystem::path m_lastHdrDirectory;
  std::filesystem::path m_lastSkyPresetDirectory;  // where the last preset was read or written
  std::filesystem::path m_lastImageDirectory;
  // Default filename offered by the Save Image / Save Screen Image dialogs: the loaded scene's
  // name (.jpg) until the user saves under a different name, reset on New Scene / new scene load.
  std::filesystem::path m_imageSaveFilename;

  //--------------------------------------------------------------------------------------------------
  //
  //
  nvapp::Application*        m_app{};               // Application pointer
  VkDevice                   m_device{};            // Convenient
  nvvk::RayPicker            m_rayPicker{};         // Ray picker
  nvvk::RayPicker            m_anchorPicker{};      // Ray picker for the camera anchor (see m_pendingAnchorPick)
  nvutils::ProfilerTimeline* m_profilerTimeline{};  // Timeline profiler
#ifdef USE_NVMCP
  // Guards the *lifetime* of m_profilerTimeline (not its contents, which are already mutex-guarded
  // inside the profiler). Elements detach in registration order, so this renderer destroys the
  // timeline while the MCP element is still serving: a worker thread can be inside a profiler read
  // at that moment. Held for one profiler call at a time, never across a wait for a frame.
  mutable std::mutex m_profilerTimelineMutex;
#endif
  nvvk::ProfilerGpuTimer                   m_profilerGpuTimer{};  // GPU profiler
  std::shared_ptr<AnchorCameraManipulator> m_cameraManip;         // Camera manipulator

  nvutils::PerformanceTimer m_cpuTimer;               // CPU performance timer (path-tracer accumulation window)
  bool                      m_cpuTimePrinted{false};  // Track if CPU time has been printed

#ifndef NDEBUG
  bool m_validateGpuSync{true};
  bool m_skipGpuSyncValidation{false};  // GPU transform path skipped uploadRenderNodes / CPU TLAS sync
#endif

  uint32_t m_maxTextures{100'000U};  // Maximum number of material images (eTextures SAMPLED_IMAGE array)
  uint32_t m_maxSamplers{0U};        // Maximum number of samplers (eSamplers SAMPLER array); set from device limits

  Resources  m_resources;
  PathTracer m_pathTracer;  // Path tracer renderer
  Rasterizer m_rasterizer;  // Rasterizer renderer

  // New Scene Browser system (parallel implementation)
  SceneSelection m_sceneSelection;  // Shared selection state
  UiSceneBrowser m_sceneBrowser;    // New scene browser
  UiEnvironment  m_uiEnvironment;   // Environment panel
  SkySun         m_skySun;          // Who the sun is, and where it points
  UiInspector    m_inspector;       // New inspector
  ThumbnailCache m_thumbnailCache;  // Bounded ImGui thumbnails for scene textures/images

  UiToasts      m_toasts;  // Transient error/info notifications (e.g. failed image import)
  BusyWindow    m_busy;
  Silhouette    m_silhouette;     // Silhouette renderer
  VisualHelpers m_visualHelpers;  // Grid + transform gizmo overlay

  // What the bounding volume overlay's line list was built from; rebuilt when any of it changes.
  struct BoundsLinesKey
  {
    int         selectedNode = -1;  // the node whose volume is drawn for the selection, or -1
    bool        all          = false;
    const void* scene        = nullptr;
    uint64_t    transformRev = 0;
    size_t      nodes        = 0;
    size_t      shapes       = 0;
    int         currentScene = -1;
    bool        operator==(const BoundsLinesKey&) const = default;
  } m_boundsLinesKey;
  OverlayVk::Layer* m_boundsOverlay = nullptr;  // the overlay layer that holds the wireframes; owned by m_visualHelpers
  void              updateBoundingVolumeLines();

  // The glyphs of the lights and cameras: an overlay layer, rebuilt only when what they are made of changes.
  NodeIcons         m_nodeIcons;
  OverlayVk::Layer* m_iconsOverlay = nullptr;  // owned by m_visualHelpers
  bool  nodeIconsShown();  // there is a scene, and not in presentation mode, while a still renders or an image is saved
  void  updateNodeIcons();
  float m_viewportPixelScale = 1.0F;  // viewport pixels per pixel of the glyphs and overlay lines: the display's scale
  HoverPicker m_hoverPicker;          // KHR_interactivity hover detection (docs/interactivity.md Phase E)
  EnvBaker    m_envBaker;             // Bakes analytic skies into the shared lighting environment
  SkyBruneton m_skyBruneton;          // Precomputed atmospheric scattering LUTs
  // Which environment the firefly clamp was last calibrated for, as an int so it can hold a
  // "none yet" sentinel. The clamp is a starting point the user is free to override, so it is
  // recalibrated when the environment changes *kind* and not on every re-bake.
  int m_fireflyClampCalibratedFor{-1};
  // The scene's light term (emitters + directional lights) inside the clamp as last set or followed, so an edit
  // that moves it moves the clamp by the same amount and keeps what the user set on top.
  float m_fireflyClampScenePeak{0.0f};
  // The HDR intensity inside the Auto value as last set or followed: the samples carry it, so a change moves Auto.
  float m_fireflyClampEnvIntensity{1.0f};
  bool  m_envBakeDirty{true};  // Baked environment needs rebuilding before the next frame
  // Set when a Time of Day value arrives from outside the UI -- the command line, a benchmark
  // sequence or MCP. It decides a precedence question the ini restore would otherwise settle
  // wrongly: see the post-restore hook beside the tod* declarations.
  bool m_todDrivesSun{false};
  // --animPlay: whether animations play. Re-applied to animationControl.play on every scene load,
  // which resets the animation state. The UI's Play/Pause writes it, so a pause carries over to
  // the next scene and, persisted, to the next session. Off by default in headless runs
  // (applyHeadlessDefaults).
  bool m_animPlay{true};
  // --outputSamples: save the output image when the displayed image reaches these samples per pixel
  std::string m_outputSamples;
  struct SampleCapture
  {
    std::string           parsedFrom;       // m_outputSamples the targets were parsed from
    std::vector<int>      targets;          // Sorted, unique
    size_t                next{0};          // First target not saved yet
    int                   lastSamples{-1};  // Displayed image of the previous frame
    int                   lastSource{-1};   // DisplayBuffer of the previous frame
    std::filesystem::path pending;          // Saved in onPostRender, once the frame is submitted
  } m_sampleCapture;
  bool                  m_envPreviewPending{false};  // Record a colour-only re-bake into this frame
  bool                  m_envCommitOwed{false};      // Previewed at least once; owes a commit once the edits stop
  bool                  m_envOwnedByBaker{false};    // hdrIbl currently points at EnvBaker's image, not a loaded file
  std::filesystem::path m_startupHdr;                // see setStartupHdr()
  std::filesystem::path m_lastHdrFile;               // Last HDR handed to createHDR, replayed when returning to eHdr
  EnvironmentState      m_environmentSky;            // Sky the loaded scene authors, preserved verbatim for save
  bool                  m_environmentSkyPending{false};  // Authored sky parsed but not yet pushed to settings
  std::filesystem::path m_pendingLoadSkyPreset;          // Start-up --loadSkyPreset, applied at the frame top
  std::filesystem::path m_pendingOpenScene;              // Scene-graph "open referenced glTF", loaded at the frame top
  std::filesystem::path m_pendingSaveSkyPreset;          // Start-up --saveSkyPreset, written after the load

  // Undo/Redo
  UndoStack m_undoStack;

  // Application-level delete confirmation (shared with scene browser via pointers)
  int  m_pendingDeleteNode        = -1;
  bool m_openDeletePopupNextFrame = false;

  // Gizmo TRS local storage (pointers passed to TransformHelperVk)
  glm::vec3 m_gizmoPosition{0.f};
  glm::vec3 m_gizmoRotation{0.f};  // Euler angles in degrees
  glm::vec3 m_gizmoScale{1.f};
  glm::mat4 m_gizmoParentWorldMatrix{1.f};
  int       m_gizmoNodeIndex = -1;

  // Gizmo TRS snapshot for undo (captured at drag start)
  glm::vec3 m_gizmoSnapshotT{0.f};
  glm::quat m_gizmoSnapshotR{1, 0, 0, 0};
  glm::vec3 m_gizmoSnapshotS{1.f};

  // KHR_interactivity hover state: the glTF node currently under the cursor, -1 for none. Driven
  // by m_hoverPicker's async G-buffer readback (see updateHoverState()); also settable directly
  // by the `hovernode`/`clearhover` script commands for deterministic testing.
  int m_hoveredNodeIndex = -1;
  // Viewport camera as followGltfCamera() last set it; any difference means the user navigated.
  glm::dvec3 m_followEye{0.0}, m_followCenter{0.0}, m_followUp{0.0, 1.0, 0.0};
  double     m_followFov       = 0.0;
  int        m_followCameraIdx = -1;  // camera the saved pose belongs to
  bool       m_followPoseValid = false;
  // Cursor position captured during the UI phase (updateHoverCursorPosition(), ui_renderer.cpp)
  // for onRender()'s later use - ImGui hover/cursor queries aren't valid from onRender() itself.
  glm::ivec2 m_hoverCursorPixel{-1, -1};
  bool       m_hoverCursorInViewport = false;

  // Async click ray-pick (avoids the ~300ms stall of the old synchronous submitAndWaitTempCmdBuffer
  // path - see docs/interactivity.md's design note). A click captured during the UI phase
  // (mouseClickedInViewport(), ui_renderer.cpp) becomes a PendingClickPick with everything the pick
  // needs baked in *at click time* (camera state, normalized cursor position, single/double-click
  // classification) - no GPU work yet. onRender(cmd) then records m_rayPicker.run(cmd, ...) into the
  // frame's own command buffer (next to m_hoverPicker.requestReadback - the TLAS is already proven
  // valid there) and moves it into a PendingClickResult carrying just the frame semaphore to poll.
  // updateClickPickState() (called next to updateHoverState()) polls that semaphore non-blocking and,
  // once signaled, reads m_rayPicker.getResult() and applies it via applyClickPickResult(). A newer
  // click simply overwrites whichever of these is pending - nvvk::RayPicker has one internal result
  // buffer, so only the most recent run() before a getResult() call is ever meaningful anyway.
  struct PendingClickPick
  {
    glm::mat4 modelViewInv;
    glm::mat4 perspectiveInv;
    int       isOrthographic;
    glm::vec2 pickPos;
    bool      isDoubleClick;
  };
  std::optional<PendingClickPick> m_pendingClickPick;
  struct PendingClickResult
  {
    nvvk::SemaphoreState semaphoreState;
    bool                 isDoubleClick;
  };
  std::optional<PendingClickResult> m_pendingClickResult;

  // Async ray-pick of the camera anchor (Shift+drag, see camera_controls.hpp), on the same pattern as
  // the click pick above but with its own picker, since a Shift+click also queues a selection pick.
  // The answer goes to AnchorCameraManipulator::resolveAnchor(), and a dropped pick must answer too,
  // or the drag waiting on it stays frozen. A new request drops the answer of one still in flight.
  std::optional<nvvk::RayPicker::PickInfo> m_pendingAnchorPick;
  std::optional<nvvk::SemaphoreState>      m_pendingAnchorResult;

  // Non-blocking GPU loading pipeline (see timeline_pipeline.hpp for details).
  // Worker threads enqueue command buffers; the main thread calls poll() each frame.
  TimelinePipeline m_loadPipeline;

  glm::mat4 m_prevMVP{1.f};  // Previous MVP matrix for motion vectors

  VkCommandPool m_transientCmdPool{};  // Command pool for transient command buffers

  // File > Render Image: the recipe of this session, and the render itself (renderer_recipe.cpp). The
  // render takes the viewport over: the render targets are resized to the image's resolution, the
  // sample cap is the image's, and both are put back when the image is saved or the render cancelled.
  [[nodiscard]] render_image::Options renderImageDefaults() const;
  bool                                writeRenderRecipe(const render_image::Options& options, std::string& error) const;
  bool                                startStillRender(const render_image::Options& options, std::string& error);
  void                                updateStillRender();  // top of the frame: resize in, cancel, resize back
  void                                resizeTargetsNow(const VkExtent2D& size);
  void                                finishStillRender();  // after the frame that completed it: save the image
  void                                resizeTargets(VkCommandBuffer cmd, const VkExtent2D& size);
  render_image::Dialog                m_renderImage;
  render_image::StillRender           m_still;
  VkExtent2D                          m_panelSize{};  // what the viewport panel asked for; the targets return to it
  int                                 m_stillSavedMaxSamples{0};
  bool                                m_stillSavedAnimPlay{false};  // the animation and the KHR_interactivity graph are
  bool                                m_stillSavedInteractivityPlay{false};  // paused while the image renders
  bool                                m_stillResize{false};   // the targets still have to take the image's size
  bool                                m_stillRestore{false};  // and, at the end, the panel's size back
  bool m_stillSave{false};  // the image is complete: save it once this frame is submitted

  SettingsRegistry                m_settings;           // Single declaration point for every setting
  nvgui::SettingsHandler          m_settingsHandler;    // Settings handler for ImGui.ini
  const nvutils::ParameterParser* m_parameterParser{};  // CLI parameter parser, for INI load filtering (see wasParsed)
  // ImGui.ini restore runs in Application::run() *after* onAttach and writes storage directly, so
  // it bypasses the per-setting callbackSuccess. Run any opted-in post-restore hooks once on the
  // first frame to refresh derived state (e.g. Resources::sunDirection from the restored
  // sunAzimuth/Elevation).
  bool m_pendingRestoreCallbacks{true};

  // Requested from the Windows menu, consumed by applyPendingResets() at the top of the UI pass.
  bool m_pendingResetLayout{false};
  bool m_pendingResetSettings{false};
  bool m_openResetAllPopupNextFrame{false};

  // A save waiting on the "Save as glTF 2.1" confirmation (see requestSave).
  struct PendingVersionSave
  {
    std::filesystem::path       filename{};
    bool                        selfContained{false};
    nvvkgltf::SaveVersionChange change{};
    bool                        openPopup{false};
  } m_pendingVersionSave;

  // save() with an optional "ask before changing the version" report (see Scene::save).
  bool saveScene(const std::filesystem::path& filename, bool selfContained, nvvkgltf::SaveVersionChange* askBeforeChangingVersion);

  // Presentation mode. The registered parameter (--presentationMode, MCP) is only the request;
  // updatePresentationMode() applies it and writes the actual state back, so every path -- F11,
  // Esc, the View menu, the command line, MCP -- goes through the same enter/leave.
  PresentationMode m_presentation;
  bool             m_presentationModeRequested{false};

  ui::help::HelpState m_help;  // Help menu windows (ui_help.hpp)

  // Every menu / toolbar / keyboard command (ui_commands.hpp), filled by registerCommands().
  ui::CommandRegistry m_commands;
  // File and Tools commands that open a dialog or rebuild the scene only raise a request here;
  // renderMenu() carries them out once the menus are closed.
  struct MenuRequests
  {
    bool newScene{false};
    bool openFile{false};
    bool mergeFile{false};
    bool referenceFile{false};
    bool loadHdrFile{false};
    bool saveFile{false};
    bool saveAsFile{false};
    bool saveSelfContainedAsFile{false};
    bool saveImageFile{false};
    bool saveScreenFile{false};
    bool reloadShaders{false};
    bool compactScene{false};
    bool createBoundingVolumes{false};
  } m_menuRequests;

  BenchmarkController m_benchmark;
};

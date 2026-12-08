/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

// File > Render Image: the render recipe of the current session, and the render (see ui_render_image.hpp).

#include <fstream>

#include <fmt/format.h>

#include <nvvk/check_error.hpp>
#include <nvvk/commands.hpp>

#include <nvutils/file_operations.hpp>

#include "image_webp_writer.hpp"
#include "renderer.hpp"
#include "ui_render_image.hpp"

// The values the popup starts from: what the viewport shows now.
render_image::Options GltfRenderer::renderImageDefaults() const
{
  render_image::Options options;
  const VkExtent2D      size = m_resources.gBuffers.getSize();
  options.size               = {int(size.width), int(size.height)};
  options.samples            = m_resources.settings.maxSamples;

  std::error_code             ec;
  const std::filesystem::path scene =
      m_resources.getScene() ? std::filesystem::absolute(m_resources.getScene()->getFilename(), ec) : std::filesystem::path{};
  const std::filesystem::path dir = !m_imageSaveFilename.empty() ? m_imageSaveFilename.parent_path() : scene.parent_path();
  options.output = dir / (scene.stem().string() + "_render.png");
  options.recipe = options.output.parent_path() / (options.output.stem().string() + ".recipe.txt");
  return options;
}

// One command-line config file that reproduces the viewport: the scene, the environment, the
// camera, then every setting that is not at its default, and last what the popup chose. A later
// line wins, so the popup's values override the settings'.
//
// Settings are written by name and only when they changed, which is what lets another build render
// the recipe: it needs to know the names of the settings that were changed, and nothing else.
bool GltfRenderer::writeRenderRecipe(const render_image::Options& options, std::string& error) const
{
  if(!m_resources.getScene() || !m_resources.getScene()->valid() || m_resources.getScene()->getFilename().empty())
  {
    error = "There is no scene file to render";
    return false;
  }

  // The recipe and the sky preset next to it go in this folder
  std::error_code ec;
  std::filesystem::create_directories(options.recipe.parent_path(), ec);

  std::string text =
      "# vk_gltf_renderer render recipe, schema 1\n"
      "# Run:  vk_gltf_renderer <this file>\n"
      "# One '--setting value' per line; the settings are the application's command-line options.\n";
  const auto path = [](const std::filesystem::path& p) {
    std::error_code ec;
    return SettingsRegistry::quoteArgument(nvutils::utf8FromPath(std::filesystem::absolute(p, ec)));
  };

  // What to render
  text += fmt::format("--scenefile {}\n", path(m_resources.getScene()->getFilename()));

  // The environment is always named: an explicit --envSystem outranks the sky the scene authored, so
  // HDR and None stay what they are instead of becoming that sky.
  const shaderio::EnvSystem env = m_resources.settings.envSystem;
  text += fmt::format("--envSystem {}\n", int(env));
  if(env == shaderio::EnvSystem::eHdr)
  {
    if(!m_lastHdrFile.empty())
      text += fmt::format("--hdrfile {}\n", path(m_lastHdrFile));
  }
  else if(env == shaderio::EnvSystem::eSky || env == shaderio::EnvSystem::eGradient || env == shaderio::EnvSystem::ePlain)
  {
    // A sky has no file of its own: write it as a preset next to the recipe. Only for the modes that
    // render one: with None selected, the descriptor is the scene's preserved sky, not the image's.
    const std::filesystem::path preset = options.recipe.parent_path() / (options.recipe.stem().string() + ".sky.json");
    if(!skyDescriptorFromSettings(preset).has_value() || !saveSkyPreset(preset))
    {
      error = fmt::format("Cannot write the sky {}", nvutils::utf8FromPath(preset));
      return false;
    }
    text += fmt::format("--loadSkyPreset {}\n", path(preset));
  }
  text += fmt::format("--cameraString \"{}\"\n", m_cameraManip->getCamera().getString());

  // How to render it
  text += m_settings.changedArguments();

  // Setting the samples per frame turns adaptive sampling off (--ptSamples' callback), whatever the
  // order of the lines above: say what the viewport has.
  text += fmt::format("--ptAdaptiveSampling {}\n", m_pathTracer.m_adaptiveSampling ? 1 : 0);

  // What the popup chose, and that this is a render and not a window
  text += fmt::format("--headless\n--frames 0\n--size {} {}\n--ptMaxSamples {}\n--output {}\n", options.size.x,
                      options.size.y, options.samples, path(options.output));

  std::ofstream file(options.recipe, std::ios::binary);
  if(file)
    file << text;
  file.close();  // the data is buffered: a full disk shows up on the flush at close, not on the write
  if(!file)
  {
    error = fmt::format("Cannot write {}", nvutils::utf8FromPath(options.recipe));
    return false;
  }
  return true;
}

//--------------------------------------------------------------------------------------------------
// File > Render Image
//
// The render runs in the application, on the frames it already draws: no second device and no
// second copy of the scene. It takes the viewport over for its length: the render targets are
// resized to the image (updateStillRender, at the top of the next frame), the sample cap is the
// image's, and the viewport shows the image accumulating. The UI is locked meanwhile, so nothing
// moves the camera or resets the accumulation. When the accumulation is complete -- and denoised,
// as for a headless run -- the frame that shows it is saved (finishStillRender, once it is
// submitted), and the targets and the cap go back to what they were.

bool GltfRenderer::startStillRender(const render_image::Options& options, std::string& error)
{
  if(m_still.active())
  {
    error = "A render is already running";
    return false;
  }
  if(!hasValidScene())
  {
    error = "There is no scene to render";
    return false;
  }
  if(m_resources.settings.renderSystem != RenderingMode::ePathtracer)
  {
    error = "Render Image uses the path tracer: switch the renderer to it first";
    return false;
  }

  if(nvutils::extensionMatches(options.output, ".webp")
     && (static_cast<uint32_t>(options.size.x) > kMaxWebpSaveDimension || static_cast<uint32_t>(options.size.y) > kMaxWebpSaveDimension))
  {
    error = "WebP stores at most " + std::to_string(kMaxWebpSaveDimension) + " pixels per side: pick a smaller size or another format";
    return false;
  }

  std::error_code ec;
  std::filesystem::create_directories(options.output.parent_path(), ec);

  // A playing animation or interactivity graph changes the scene every frame, which restarts the
  // accumulation: pause them
  m_stillSavedAnimPlay                  = m_animPlay;
  m_stillSavedInteractivityPlay         = m_resources.interactivityControl.play;
  m_animPlay                            = false;
  m_resources.animationControl.play     = false;
  m_resources.interactivityControl.play = false;
  m_stillSavedMaxSamples                = m_resources.settings.maxSamples;
  m_resources.settings.maxSamples       = options.samples;
  m_still.begin(options.output, options.size, options.samples);
  m_stillResize = true;
  m_stillSave   = false;
  return true;
}

// The render targets change size at the top of the UI pass, the way the application resizes its viewport: with the
// queue idle and the work in a command buffer of its own. Inside the frame's command buffer, the
// previous frames in flight would still be using the images (and the DLSS feature) being replaced.
void GltfRenderer::resizeTargetsNow(const VkExtent2D& size)
{
  const VkQueue queue = m_app->getQueue(0).queue;
  NVVK_CHECK(vkQueueWaitIdle(queue));
  VkCommandBuffer cmd{};
  NVVK_CHECK(nvvk::beginSingleTimeCommands(cmd, m_device, m_transientCmdPool));
  resizeTargets(cmd, size);
  NVVK_CHECK(nvvk::endSingleTimeCommands(cmd, m_device, m_transientCmdPool, queue));
}

void GltfRenderer::updateStillRender()
{
  if(m_still.active() && m_still.cancelRequested())
  {
    m_still.finish(render_image::StillRender::State::eCancelled);
    m_stillResize  = false;
    m_stillSave    = false;
    m_stillRestore = true;
  }
  if(m_stillResize)
  {
    resizeTargetsNow({uint32_t(m_still.size().x), uint32_t(m_still.size().y)});
    m_stillResize = false;
  }
  if(m_stillRestore)
  {
    m_resources.settings.maxSamples       = m_stillSavedMaxSamples;
    m_animPlay                            = m_stillSavedAnimPlay;
    m_resources.animationControl.play     = m_stillSavedAnimPlay;
    m_resources.interactivityControl.play = m_stillSavedInteractivityPlay;
    resizeTargetsNow(m_panelSize);
    m_stillRestore = false;
  }
  if(m_still.active())
    m_still.update(m_resources.accumulatedSamples);
}

// The frame with the final image is submitted: save it (the same rule as File > Save Image: a .hdr is
// the linear render, anything else what the viewport shows), then give the viewport back.
void GltfRenderer::finishStillRender()
{
  m_stillSave = false;
  if(!m_still.active() || !m_app)
    return;
  // Cancel was pressed during the frame that completed the image: nothing is saved, and the next
  // frame's updateStillRender() restores the viewport
  if(m_still.cancelRequested())
    return;

  const bool written = saveViewportImage(m_still.output()) == VK_SUCCESS;
  m_still.update(m_still.totalSamples());
  m_still.finish(written ? render_image::StillRender::State::eDone : render_image::StillRender::State::eFailed,
                 written ? std::string{} : "The image could not be written: " + nvutils::utf8FromPath(m_still.output()));
  m_stillRestore = true;
}

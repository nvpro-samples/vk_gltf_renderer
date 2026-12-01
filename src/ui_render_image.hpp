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

#pragma once

// File > Render Image: the popup that asks for the few things worth changing (output file,
// resolution, samples), the strip that follows the render over the viewport, and the window that
// reports the result.
//
// The render runs in the application, on the frames it already draws: GltfRenderer resizes its render
// targets to the image's resolution, accumulates to the requested samples while the viewport shows the
// image growing, saves it, and returns to the viewport's size (renderer_recipe.cpp). StillRender is
// that job's state, shared by the renderer that advances it and the window that reports it; it is
// touched from the application thread only.
//
// The same file also writes the render recipe: an ordinary command-line config file holding the
// scene, the environment, the camera and every setting that differs from its default, plus
// `--headless`. `vk_gltf_renderer recipe.txt` renders it, with this build or any other.

#include <chrono>
#include <filesystem>
#include <functional>
#include <string>

#include <glm/glm.hpp>


struct GLFWwindow;

namespace render_image {

// What the popup edits. Everything else in the recipe is the application's current settings.
class StillRender
{
public:
  enum class State
  {
    eIdle,
    eRunning,
    eDone,
    eCancelled,
    eFailed,
  };

  // A render begins: `samples` is where it stops.
  void begin(const std::filesystem::path& output, const glm::ivec2& size, int samples)
  {
    m_output          = output;
    m_size            = size;
    m_total           = samples;
    m_samples         = 0;
    m_cancelRequested = false;
    m_message.clear();
    m_begin   = std::chrono::steady_clock::now();
    m_elapsed = -1.0;
    m_state   = State::eRunning;
  }
  void update(int samples) { m_samples = samples; }
  void finish(State state, const std::string& message = {})
  {
    m_state   = state;
    m_message = message;
    m_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - m_begin).count();
  }
  void requestCancel() { m_cancelRequested = m_state == State::eRunning; }

  [[nodiscard]] State                        state() const { return m_state; }
  [[nodiscard]] bool                         active() const { return m_state == State::eRunning; }
  [[nodiscard]] bool                         cancelRequested() const { return m_cancelRequested; }
  [[nodiscard]] int                          samples() const { return m_samples; }
  [[nodiscard]] int                          totalSamples() const { return m_total; }
  [[nodiscard]] const glm::ivec2&            size() const { return m_size; }
  [[nodiscard]] const std::filesystem::path& output() const { return m_output; }
  [[nodiscard]] const std::string&           message() const { return m_message; }  // why it failed
  [[nodiscard]] double                       elapsedSeconds() const
  {
    if(m_state == State::eIdle)
      return 0.0;
    return m_elapsed >= 0.0 ? m_elapsed : std::chrono::duration<double>(std::chrono::steady_clock::now() - m_begin).count();
  }

private:
  State                                 m_state{State::eIdle};
  bool                                  m_cancelRequested{false};
  int                                   m_samples{0};
  int                                   m_total{0};
  glm::ivec2                            m_size{0};
  std::filesystem::path                 m_output;
  std::string                           m_message;
  std::chrono::steady_clock::time_point m_begin{};
  double                                m_elapsed{-1.0};
};

struct Options
{
  std::filesystem::path output;
  std::filesystem::path recipe;
  glm::ivec2            size{1920, 1080};
  int                   samples{1024};  // --ptMaxSamples: where the render stops
};

class Dialog
{
public:
  // Each returns false, with `error` set, when it could not do its part.
  using Action = std::function<bool(const Options& options, std::string& error)>;

  // Show the popup, starting from `defaults` (the application's current values).
  void open(const Options& defaults);

  // Once per frame, wherever popups may be drawn. `writeRecipe` saves the recipe, `startRender` begins
  // the render that `still` then reports.
  void draw(GLFWwindow* window, const Action& writeRecipe, const Action& startRender, StillRender& still);

private:
  void drawSetup(GLFWwindow* window, const Action& writeRecipe, const Action& startRender, const StillRender& still);
  void drawProgress(StillRender& still);
  void drawResult(const StillRender& still);

  Options     m_options;
  Options     m_defaults;
  bool        m_openRequested{false};
  bool        m_recipeFollowsOutput{true};  // until the user picks a recipe file of their own
  bool        m_lockAspect{true};           // resolution keeps m_aspect when one side is edited
  float       m_aspect{1.0F};
  bool        m_wasActive{false};
  bool        m_showResult{false};
  char        m_outputText[1024]{};
  char        m_recipeText[1024]{};
  bool        m_messageIsError{false};
  std::string m_message;  // the last thing that went wrong, or was saved
};

}  // namespace render_image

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

#include "ui_render_image.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <fmt/format.h>
#include <imgui.h>

#include <nvgui/file_dialog.hpp>
#include <nvgui/fonts.hpp>
#include <nvutils/file_operations.hpp>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#else
#include <unistd.h>
#endif

namespace render_image {

namespace {

// Open a file or a folder with the system's default program (the image viewer, the file browser)
void openPath(const std::filesystem::path& path)
{
#if defined(_WIN32)
  ShellExecuteW(nullptr, L"open", path.wstring().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
  const std::string text = path.string();
  if(fork() == 0)
  {
    execlp("xdg-open", "xdg-open", text.c_str(), static_cast<char*>(nullptr));
    _exit(127);
  }
#endif
}

void setText(char* buffer, size_t size, const std::filesystem::path& path)
{
  std::snprintf(buffer, size, "%s", nvutils::utf8FromPath(path).c_str());
}

std::filesystem::path pathFromText(const char* text)
{
  return nvutils::pathFromUtf8(text);
}

std::filesystem::path recipeNextTo(const std::filesystem::path& output)
{
  return output.parent_path() / (output.stem().string() + ".recipe.txt");
}

constexpr float kRounding   = 8.0F;     // corner radius of both windows
constexpr int   kMaxSamples = 1000000;  // the upper bound ptMaxSamples accepts

float aspectOf(const glm::ivec2& size)
{
  return size.y > 0 ? float(size.x) / float(size.y) : 1.0F;
}

// A path as one word of a terminal command. A POSIX shell still expands $(...) and `...` inside double
// quotes, and a scene's name is not ours to trust: single quotes expand nothing, and a quote in the
// name is closed, escaped and reopened. Windows' cmd has no such substitution inside double quotes.
std::string shellWord(const std::filesystem::path& path)
{
  const std::string text = nvutils::utf8FromPath(path);
#if defined(_WIN32)
  return "\"" + text + "\"";
#else
  std::string word = "'";
  for(const char c : text)
    word += c == '\'' ? std::string("'\\''") : std::string(1, c);
  return word + "'";
#endif
}

// What to type in a terminal to render the recipe with this executable
std::string renderCommand(const std::filesystem::path& recipe)
{
  return shellWord(nvutils::getExecutablePath()) + " " + shellWord(recipe);
}

}  // namespace

void Dialog::open(const Options& defaults)
{
  m_defaults            = defaults;
  m_options             = defaults;
  m_recipeFollowsOutput = true;
  m_message.clear();
  m_messageIsError = false;
  setText(m_outputText, sizeof(m_outputText), m_options.output);
  setText(m_recipeText, sizeof(m_recipeText), m_options.recipe);
  m_aspect        = aspectOf(m_options.size);
  m_openRequested = true;
}

void Dialog::draw(GLFWwindow* window, const Action& writeRecipe, const Action& startRender, StillRender& still)
{
  if(still.active())
  {
    m_wasActive  = true;
    m_showResult = false;
  }
  else if(m_wasActive)  // it just ended
  {
    m_wasActive  = false;
    m_showResult = true;
  }
  drawSetup(window, writeRecipe, startRender, still);
  drawProgress(still);
  drawResult(still);
}

//--------------------------------------------------------------------------------------------------
// The popup

void Dialog::drawSetup(GLFWwindow* window, const Action& writeRecipe, const Action& startRender, const StillRender& still)
{
  constexpr const char* kTitle = "Render Image";
  if(m_openRequested)
  {
    ImGui::OpenPopup(kTitle);
    m_openRequested = false;
  }

  ImGui::SetNextWindowSize(ImVec2(560, 0), ImGuiCond_Appearing);
  // A window with a close button and rounded corners, like the progress window that follows
  bool open = true;
  ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, kRounding);  // modal popups round by this one
  const bool visible = ImGui::BeginPopupModal(kTitle, &open, ImGuiWindowFlags_AlwaysAutoResize);
  ImGui::PopStyleVar();
  if(!visible)
    return;

  const float browseWidth = ImGui::CalcTextSize("Browse...").x + ImGui::GetStyle().FramePadding.x * 2.0F;
  const float fieldWidth  = ImGui::GetContentRegionAvail().x - browseWidth - ImGui::GetStyle().ItemSpacing.x;

  ImGui::TextUnformatted("Output image");
  ImGui::SetNextItemWidth(fieldWidth);
  ImGui::InputText("##output", m_outputText, sizeof(m_outputText));
  ImGui::SameLine();
  if(ImGui::Button("Browse...##output"))
  {
    const std::filesystem::path picked =
        nvgui::windowSaveFileDialog(window, "Render Image: Output Image",
                                    "Image Files|*.png;*.jpg;*.webp;*.hdr|PNG Files|*.png|JPG Files|*.jpg|WebP Files|*.webp|HDR Files|*.hdr",
                                    pathFromText(m_outputText));
    if(!picked.empty())
      setText(m_outputText, sizeof(m_outputText), picked);
  }
  if(m_recipeFollowsOutput)
    setText(m_recipeText, sizeof(m_recipeText), recipeNextTo(pathFromText(m_outputText)));

  ImGui::TextUnformatted("Resolution");
  const glm::ivec2 previous = m_options.size;
  ImGui::SetNextItemWidth(110.0F);
  ImGui::InputInt("##width", &m_options.size.x, 0, 0);
  ImGui::SameLine();
  ImGui::SetNextItemWidth(110.0F);
  ImGui::InputInt("##height", &m_options.size.y, 0, 0);
  if(m_lockAspect && m_aspect > 0.0F)  // the field that changed leads, the other follows
  {
    if(m_options.size.x != previous.x)
      m_options.size.y = int(std::lround(float(m_options.size.x) / m_aspect));
    else if(m_options.size.y != previous.y)
      m_options.size.x = int(std::lround(float(m_options.size.y) * m_aspect));
  }
  m_options.size = glm::clamp(m_options.size, glm::ivec2(1), glm::ivec2(16384));
  ImGui::SameLine();
  if(ImGui::Button("Use Viewport"))
  {
    m_options.size = m_defaults.size;
    m_aspect       = aspectOf(m_options.size);
  }
  ImGui::SameLine();
  if(ImGui::Checkbox("Lock aspect ratio", &m_lockAspect))
    m_aspect = aspectOf(m_options.size);  // keep the shape it has now

  ImGui::TextUnformatted("Samples per pixel");
  ImGui::SetNextItemWidth(220.0F);
  ImGui::InputInt("##samples", &m_options.samples, 64, 1024);
  m_options.samples = std::clamp(m_options.samples, 1, kMaxSamples);

  ImGui::TextUnformatted("Recipe file");
  ImGui::SetNextItemWidth(fieldWidth);
  if(ImGui::InputText("##recipe", m_recipeText, sizeof(m_recipeText)))
    m_recipeFollowsOutput = false;
  ImGui::SameLine();
  if(ImGui::Button("Browse...##recipe"))
  {
    const std::filesystem::path picked =
        nvgui::windowSaveFileDialog(window, "Render Image: Recipe", "Render Recipe|*.txt", pathFromText(m_recipeText));
    if(!picked.empty())
    {
      setText(m_recipeText, sizeof(m_recipeText), picked);
      m_recipeFollowsOutput = false;
    }
  }
  if(ImGui::Button("Copy Render Command"))
    ImGui::SetClipboardText(renderCommand(pathFromText(m_recipeText)).c_str());
  ImGui::SameLine();
  ImGui::TextDisabled("(?)");
  if(ImGui::IsItemHovered())
  {
    ImGui::SetTooltip(
        "The recipe holds the scene, environment, camera and every changed setting.\n"
        "Render it later, with this or any other build, from a command line:\n\n"
        "    vk_gltf_renderer <recipe>\n\n"
        "Options after the recipe win: --ptMaxSamples 4096 --size 3840 2160 --output big.png\n"
        "The scene is read from its file on disk, so save it first to include edits.");
  }

  ImGui::Separator();

  // Relative paths would land in the working directory, which is not where anyone looks
  std::error_code ec;
  m_options.output = std::filesystem::absolute(pathFromText(m_outputText), ec);
  m_options.recipe = std::filesystem::absolute(pathFromText(m_recipeText), ec);
  const bool valid = !m_options.output.empty() && !m_options.recipe.empty();

  ImGui::BeginDisabled(!valid || still.active());
  if(ImGui::Button("Render", ImVec2(120, 0)))
  {
    std::string error;
    if(!writeRecipe(m_options, error) || !startRender(m_options, error))
    {
      m_messageIsError = true;
      m_message        = error;
    }
    else
    {
      ImGui::CloseCurrentPopup();
    }
  }
  ImGui::EndDisabled();

  ImGui::SameLine();
  ImGui::BeginDisabled(!valid);
  if(ImGui::Button("Save Recipe Only", ImVec2(150, 0)))
  {
    std::string error;
    m_messageIsError = !writeRecipe(m_options, error);
    m_message        = m_messageIsError ? error : fmt::format("Saved {}", nvutils::utf8FromPath(m_options.recipe));
  }
  ImGui::EndDisabled();

  ImGui::SameLine();
  if(ImGui::Button("Close", ImVec2(100, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape))
    ImGui::CloseCurrentPopup();

  // What the last click did: a saved recipe is easy to miss without a word about where it went
  if(!m_message.empty())
  {
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Text, m_messageIsError ? ImVec4(1.0F, 0.45F, 0.35F, 1.0F) : ImVec4(0.55F, 0.85F, 0.45F, 1.0F));
    ImGui::TextWrapped("%s", m_message.c_str());
    ImGui::PopStyleColor();
    if(!m_messageIsError && ImGui::SmallButton("Open Folder"))
      openPath(m_options.recipe.parent_path());
  }

  ImGui::EndPopup();
}

//--------------------------------------------------------------------------------------------------
// The strip over the viewport while the render runs. The viewport shows the image growing, so the
// strip sits at its bottom edge; modal, because the render owns the application until it ends.

void Dialog::drawProgress(StillRender& still)
{
  constexpr const char* kName = "Rendering Image";
  const bool            busy  = still.active();
  if(busy && !ImGui::IsPopupOpen(kName))
    ImGui::OpenPopup(kName);
  if(!busy && !ImGui::IsPopupOpen(kName))
    return;

  const ImGuiViewport* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(ImVec2(viewport->GetWorkCenter().x, viewport->WorkPos.y + viewport->WorkSize.y - 40.0F),
                          ImGuiCond_Always, ImVec2(0.5F, 1.0F));
  ImGui::SetNextWindowSize(ImVec2(520, 0), ImGuiCond_Always);
  ImGui::PushStyleColor(ImGuiCol_ModalWindowDimBg, ImVec4(0, 0, 0, 0));  // the image stays visible
  ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, kRounding);
  const bool visible =
      ImGui::BeginPopupModal(kName, nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoTitleBar);
  ImGui::PopStyleVar();
  ImGui::PopStyleColor();
  if(!visible)
    return;

  if(!busy)
  {
    ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return;
  }

  const int         done     = still.samples();
  const int         total    = still.totalSamples();
  const double      elapsed  = still.elapsedSeconds();
  const float       fraction = total > 0 ? std::clamp(float(done) / float(total), 0.0F, 1.0F) : 0.0F;
  const std::string overlay  = fmt::format("{} / {} spp", done, total);

  ImGui::Text("Rendering %d x %d", still.size().x, still.size().y);
  ImGui::ProgressBar(fraction, ImVec2(-FLT_MIN, 0), overlay.c_str());
  std::string timing = fmt::format("Elapsed {:.0f} s", elapsed);
  if(done > 0 && total > done)
    timing += fmt::format(", about {:.0f} s left", elapsed * double(total - done) / double(done));
  ImGui::TextUnformatted(timing.c_str());
  ImGui::SameLine();
  ImGui::SetCursorPosX(ImGui::GetWindowContentRegionMax().x - 120.0F);
  if(ImGui::Button("Cancel", ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape))
    still.requestCancel();
  ImGui::EndPopup();
}

//--------------------------------------------------------------------------------------------------
// What came of it

void Dialog::drawResult(const StillRender& still)
{
  if(!m_showResult || still.state() == StillRender::State::eIdle)
    return;

  bool open = true;
  ImGui::SetNextWindowSize(ImVec2(480, 0), ImGuiCond_Appearing);
  ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5F, 0.5F));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, kRounding);
  const bool visible = ImGui::Begin("Render Image Result", &open, ImGuiWindowFlags_AlwaysAutoResize);
  ImGui::PopStyleVar();
  if(visible)
  {
    ImGui::TextUnformatted(nvutils::utf8FromPath(still.output()).c_str());
    switch(still.state())
    {
      case StillRender::State::eDone:
        ImGui::Text("Done: %d spp in %.1f s", still.totalSamples(), still.elapsedSeconds());
        if(ImGui::Button("Open Image", ImVec2(120, 0)))
          openPath(still.output());
        ImGui::SameLine();
        if(ImGui::Button("Open Folder", ImVec2(120, 0)))
          openPath(still.output().parent_path());
        ImGui::SameLine();
        break;
      case StillRender::State::eCancelled:
        ImGui::TextUnformatted("Cancelled, nothing was saved");
        break;
      case StillRender::State::eFailed:
        ImGui::TextColored(ImVec4(1.0F, 0.45F, 0.35F, 1.0F), "The render failed");
        ImGui::TextWrapped("%s", still.message().c_str());
        break;
      default:
        break;
    }
    if(ImGui::Button("Close", ImVec2(120, 0)))
      open = false;
  }
  ImGui::End();
  m_showResult = open;
}

}  // namespace render_image

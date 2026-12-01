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

// File > Render Image: the recipe's settings (only what changed, in the form the command line
// reads back) and the state of the render the application runs.

#include <glm/glm.hpp>
#include <gtest/gtest.h>

#include <nvutils/parameter_registry.hpp>

#include "settings_registry.hpp"
#include "ui_render_image.hpp"

namespace {

TEST(RenderImageSettings, OnlyChangedValuesAreWritten)
{
  nvutils::ParameterRegistry registry;
  SettingsRegistry           settings(&registry);

  int         depth    = 8;
  int         samples  = 1;
  bool        flag     = true;
  float       exposure = 1.0F;
  glm::vec3   color{0.5F, 0.25F, 1.0F};
  std::string name = "a b";
  settings.add({"depth", ""}, &depth, Persist::eNo);
  settings.add({"samples", ""}, &samples, Persist::eNo);
  settings.add({"flag", ""}, &flag, Persist::eNo);
  settings.add({"exposure", ""}, &exposure, Persist::eNo);
  settings.addVector({"color", ""}, &color, Persist::eNo);
  settings.add({"name", ""}, &name, Persist::eNo);

  EXPECT_EQ(settings.changedArguments(), "");

  depth    = 12;
  flag     = false;
  exposure = 2.5F;
  color.y  = 0.75F;
  name     = "has space";
  EXPECT_EQ(settings.changedArguments(), "--depth 12\n--flag 0\n--exposure 2.5\n--color 0.5 0.75 1\n--name \"has space\"\n");
}

TEST(RenderImageSettings, ActionsAndUndeclaredValuesAreLeftOut)
{
  nvutils::ParameterRegistry registry;
  SettingsRegistry           settings(&registry);

  int declared = 1;
  int outside  = 1;  // registered with the registry only, like --size or --device
  settings.add({"declared", ""}, &declared, Persist::eNo);
  registry.add({"outside", ""}, &outside);
  settings.addAction({"go", ""}, [] {});

  declared = 2;
  outside  = 2;
  EXPECT_EQ(settings.changedArguments(), "--declared 2\n");
}

TEST(RenderImageStill, ARenderRunsThenEnds)
{
  render_image::StillRender still;
  EXPECT_EQ(still.state(), render_image::StillRender::State::eIdle);
  EXPECT_FALSE(still.active());

  still.begin("out.png", {3840, 2160}, 4096);
  EXPECT_TRUE(still.active());
  EXPECT_EQ(still.totalSamples(), 4096);
  EXPECT_EQ(still.size(), glm::ivec2(3840, 2160));
  still.update(512);
  EXPECT_EQ(still.samples(), 512);

  still.finish(render_image::StillRender::State::eDone);
  EXPECT_FALSE(still.active());
  EXPECT_EQ(still.state(), render_image::StillRender::State::eDone);
  EXPECT_GE(still.elapsedSeconds(), 0.0);
}

TEST(RenderImageStill, CancelOnlyCountsWhileRunning)
{
  render_image::StillRender still;
  still.requestCancel();
  EXPECT_FALSE(still.cancelRequested());

  still.begin("out.png", {64, 64}, 8);
  still.requestCancel();
  EXPECT_TRUE(still.cancelRequested());

  still.finish(render_image::StillRender::State::eCancelled);
  still.begin("again.png", {64, 64}, 8);  // a new render starts with no cancel pending
  EXPECT_FALSE(still.cancelRequested());
  EXPECT_TRUE(still.message().empty());
}

TEST(RenderImageStill, AFailureKeepsItsReason)
{
  render_image::StillRender still;
  still.begin("out.png", {64, 64}, 8);
  still.finish(render_image::StillRender::State::eFailed, "disk full");
  EXPECT_EQ(still.state(), render_image::StillRender::State::eFailed);
  EXPECT_EQ(still.message(), "disk full");
}

}  // namespace

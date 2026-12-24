# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
import json
import sys
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from techniques import measure


class FakeRenderer:
    def __init__(self, supports_ser=True):
        self.settings = dict(ptOptimalShader=True, ptSamples=2, ptAdaptiveSampling=False, ptMaxDepth=8,
                             ptCaustics=False, ptShadowTransmission=True, hdrIntensity=1.0, envSystem=1)
        self.timers = ["GltfRenderer::onRender", "Caustics"]
        self.supports_ser = supports_ser
        self.windows = []

    def call(self, name, **args):
        if name == "nvpro_set_parameters":
            self.settings.update(args["values"])
            self.settings["ptUseSER"] &= self.supports_ser
        elif name == "vk_gltf_measure":
            self.windows.append((args["timer"], self.settings["ptUseSER"], args["warmup"]))
            return json.dumps(dict(samples=args["frames"], median=1.5))
        elif name == "vk_gltf_list_timers":
            return json.dumps(dict(timers=self.timers))
        elif name == "nvpro_get_parameters":
            return json.dumps(dict(parameters=[dict(name=k, value=self.settings[k]) for k in args["names"]]))
        else:
            raise AssertionError(name)


class TechniqueTests(unittest.TestCase):
    args = Namespace(spp=2, depth=8, frames=12, warmup=5, caustics=False, shadow_transmission=True,
                     intensity=1.0, no_env=False)

    def test_each_backend_occupies_each_position(self):
        renderer = FakeRenderer()
        results = measure(renderer, self.args)
        self.assertEqual({name: len(rows) for name, rows in results.items()}, {"RQ": 3, "RTX": 3, "RTX+SER": 3})
        for position in range(3):
            self.assertCountEqual(renderer.windows[position::3],
                                  [("Path Trace (RQ)", False, 5), ("Path Trace (RTX)", False, 5),
                                   ("Path Trace (RTX)", True, 5)])

    def test_single_mode_avoids_pipeline_switches(self):
        renderer = FakeRenderer()
        results = measure(renderer, self.args, only="RTX+SER")
        self.assertEqual(list(results), ["RTX+SER"])
        self.assertEqual(renderer.windows, [("Path Trace (RTX)", True, 5)] * 3)

    def test_clamped_ser_cannot_be_reported_as_ser(self):
        with self.assertRaisesRegex(RuntimeError, r"Invalid RTX\+SER window"):
            measure(FakeRenderer(supports_ser=False), self.args)

    def test_caustics_requires_photons_and_includes_full_render_timer(self):
        args = Namespace(**{**vars(self.args), "caustics": True, "no_env": True})
        renderer = FakeRenderer()
        renderer.settings.update(ptCaustics=True, envSystem=2)
        results = measure(renderer, args)
        self.assertIn("render", results["RQ"][0])
        self.assertEqual(renderer.windows[1][0], "GltfRenderer::onRender")
        renderer.timers.remove("Caustics")
        with self.assertRaisesRegex(RuntimeError, "Missing photon pass"):
            measure(renderer, args)

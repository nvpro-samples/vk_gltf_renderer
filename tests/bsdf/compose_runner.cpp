// Host side of bsdf_compose_test.slang: runs every preset against the specification oracle and checks that the BSDF agrees.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: Apache-2.0
#include BSDF_TEST_GENERATED
#include <cmath>
#include <cstdio>

static float g_in[8], g_out[32];
static void  run(int preset, int pairs)
{
  g_in[0] = float(preset);
  g_in[1] = float(pairs);
  for(float& o : g_out)
    o = 0;
  GlobalParams_0 g{};
  g.inBuf_0.data   = g_in;
  g.inBuf_0.count  = 8;
  g.outBuf_0.data  = g_out;
  g.outBuf_0.count = 32;
  ComputeVaryingInput vi{};
  vi.startGroupID = {0, 0, 0};
  vi.endGroupID   = {1, 1, 1};
  computeMain(&vi, nullptr, &g);
}

struct Preset
{
  const char* name;
  const char* clause;  // CONFORMANCE.md rows the preset exercises
};

static const Preset kPresets[] = {
    {"dielectric", "CORE-1,3,5,6"},
    {"metal", "CORE-2"},
    {"metallic 0.5", "CORE-1"},
    {"ior 1.8, specular color", "IOR-1, SPC-1,2,4"},
    {"specular color above 1", "SPC-3"},
    {"clearcoat, Nc == N", "CC-1,2"},
    {"clearcoat, Nc tilted", "CC-1,2"},
    {"clearcoat over ior 1.8", "CC-3"},
    {"sheen r = 0.5", "SH-3,4"},
    {"sheen r = 0.15", "SH-3,4"},
    {"diffuse transmission", "DT-1,2,3"},
    {"all layers", "CC-7, SH-5"},
    {"anisotropy", "AN-5"},
    {"retroreflection, metal", "RR-1,3"},
    {"retroreflection, dielectric", "RR-1,3"},
    {"ior 0", "IOR-3"},
    {"transmission, thin-walled", "TR-1..7"},
    {"transmission, volume 1 -> 1.5", "TR-1, VOL-3"},
    {"iridescence", "IRI-1,2,3"},
    {"leaving glass, specular 0.6", "SPC-5, VOL-4"},
    {"glass into water", "VOL-3,4,5"},
    {"transmission + diffuse trans.", "DT-4"},
    {"metal + transmission", "TR-4"},
    {"coat + sheen over transmission", "TR-5, CC-7"},
    {"aniso + retro + iridescence", "RR-3, AN-5, IRI-1,2"},
    {"iridescence + specular + coat", "IRI-2, IRI-7"},
    {"thin transmission, ior 2.4", "TR-1,6"},
    {"film reflectance above 1", "IRI-5"},
    {"sheen r = 1.0", "SH-3,4"},
    {"specular 0, mirror coat", "SPC-1,2, CC-1"},
    {"specular 0, rough coat", "SPC-1,2, CC-1"},
};

int main(int argc, char** argv)
{
  const int pairs = 20000;
  int       fails = 0;
  std::printf("== BSDF vs specification oracle, %d random (V, L) pairs per preset: max |diff| / (1e-3 + |spec|) | max spec value | zero mismatches\n",
              pairs);
  for(int p = 0; p < int(sizeof(kPresets) / sizeof(kPresets[0])); ++p)
  {
    run(p, pairs);
    // 2e-3, except for the mirror coat (alpha 0.01): its peak is 13000, where D(h) changes by 1 % over 1e-4 rad of h and the
    // two float32 formulations differ in the last bits of H
    const bool ok = g_out[0] < (p == 29 ? 5e-3f : 2e-3f);
    std::printf("  %-30s %-18s %.2e | %8.3f | %.0f   %s\n", kPresets[p].name, kPresets[p].clause, g_out[0], g_out[1],
                g_out[2], ok ? "agree" : "FAIL");
    if(!ok)
      ++fails;
  }
  // The core material against the full BSDF with every extension off
  run(-1, 2000);
  std::printf("== bsdf_core.h.slang against the full BSDF, extensions off: max value difference | max sampled weight difference | max density difference | different samples | absorbed (info)\n");
  std::printf("  %.2e | %.2e | %.2e | %.0f | %.0f   MIS %.2e\n", g_out[0], g_out[1], g_out[2], g_out[3], g_out[4], g_out[5]);
  auto check = [&fails](bool ok, const char* what) {
    if(!ok)
    {
      std::printf("   FAIL: %s\n", what);
      ++fails;
    }
  };
  check(g_out[0] < 1e-4f, "evaluateCore differs from evaluate with every extension off");
  check(g_out[3] == 0.0f, "sampleCore draws a different direction or event than sample with every extension off, for the same random numbers");
  check(g_out[1] < 1e-4f, "sampleCore's weight differs from sample's with every extension off");
  check(g_out[2] < 1e-4f, "sampleCore's density differs from sample's with every extension off");
  check(g_out[5] < 1e-4f, "evaluateMisCore differs from evaluateMis with every extension off: the light side of the MIS, its value or its mixture density");

  std::printf("\n%s (%d failed checks)\n", fails ? "FAILED" : "PASSED", fails);
  return fails ? 1 : 0;
}

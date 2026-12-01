// Host side of bsdf_table_test.slang: the baked GGX table against the exact albedo, for a grid of roughness and N.V.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: Apache-2.0
#include BSDF_TEST_GENERATED
#include <cmath>
#include <cstdio>
#include <initializer_list>

static float g_in[8], g_out[32];
static void  run(float roughness, float nv)
{
  g_in[0] = roughness;
  g_in[1] = nv;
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

int main()
{
  const float views[4] = {0.95f, 0.6f, 0.3f, 0.1f};
  int         fails    = 0;
  std::printf("== GGX table of nvpro_core2 (hdr_integrate_brdf, A + B) | exact albedo of the specification's BRDF\n");
  for(float r : {0.3f, 0.5f, 0.8f, 1.0f})
    for(float nv : views)
    {
      run(r, nv);
      // 1024 baked samples and a bilinear lookup: 0.02. The separable Schlick-GGX masking the table used to bake is off by 0.05 to 0.2 here.
      const bool ok = std::fabs(g_out[0] - g_out[1]) < 0.02f;
      std::printf("  roughness %.1f  NdotV %.2f   %.4f | %.4f   %s\n", r, nv, g_out[0], g_out[1], ok ? "agree" : "FAIL");
      fails += ok ? 0 : 1;
    }
  std::printf("\n%s (%d failed checks)\n", fails ? "FAILED" : "PASSED", fails);
  return fails ? 1 : 0;
}

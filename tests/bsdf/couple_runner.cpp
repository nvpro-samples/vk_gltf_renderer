// Host side of bsdf_couple_test.slang: reciprocity, the furnace and the fits of the coupling of the diffuse to the specular.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: Apache-2.0
#include BSDF_TEST_GENERATED
#include <cmath>
#include <cstdio>
#include <initializer_list>

static float g_in[8], g_out[32];
static void  run(float roughness, float mu, int what, float f0 = 0.04f)
{
  g_in[0] = roughness;
  g_in[1] = mu;
  g_in[2] = float(what);
  g_in[3] = f0;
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
  int fails = 0;
  std::printf("== Diffuse coupled to the specular (Kulla and Conty): albedo of the diffuse | 1 - E(V) | diffuse + specular | the same with fresnel_mix | reciprocity\n");
  for(float f0 : {0.04f, 0.3f, 1.0f})
    for(float r : {0.05f, 0.2f, 0.5f, 0.8f, 1.0f})
      for(float mu : {0.9f, 0.5f, 0.2f, 0.05f})
      {
        run(r, mu, 0, f0);
        // The albedo of the coupled diffuse is 1 - E (E with the specular's multiple scattering) within the quadrature of the 128 x 64
        // cells and the 129-node table, and the average of the multiple-scattering factor that diffuseLeft takes at the average S:
        // 5e-3 for the dielectric of 0.04, 3e-2 where that factor is large (F0 up to 1, rough). The furnace is 1 within the same, from
        // below at worst; with fresnel_mix it is not (printed)
        const float tol     = f0 > 0.1f ? 3e-2f : 5e-3f;
        const bool  coupled = std::fabs(g_out[0] - g_out[1]) < tol;
        const bool  total   = g_out[2] > 1.0f - tol && g_out[2] < 1.0f + tol;
        // reciprocal, and the coupling is what was checked: it is not fresnel_mix (at F0 = 1 both are 0, nothing to tell apart)
        const bool recip = g_out[4] < 1e-4f && (f0 > 0.9f || g_out[5] > 1e-3f);
        std::printf("  F0 %.2f  roughness %.2f  mu %.2f   %.4f | %.4f | %.4f | %.4f | %.1e   %s\n", f0, r, mu, g_out[0],
                    g_out[1], g_out[2], g_out[3], g_out[4], coupled && total && recip ? "ok" : "FAIL");
        fails += (coupled && total && recip) ? 0 : 1;
      }
  std::printf("== Averages of E over the view: table | fit, for S (Fresnel 1) and W ((1 - V.H)^5 part)\n");
  for(float r : {0.05f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f})
  {
    run(r, 0.5f, 1);
    const bool ok = std::fabs(g_out[0] - g_out[1]) < 1e-2f && std::fabs(g_out[2] - g_out[3]) < 1e-2f;
    std::printf("  roughness %.2f   S %.4f | %.4f   W %.4f | %.4f   %s\n", r, g_out[0], g_out[1], g_out[2], g_out[3],
                ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
  }
  std::printf("== A volume boundary: the diffuse integral on the denser side, with the table | without (equal: total internal reflection is not in the table's Fresnel), on the air side (coupled: they differ)\n");
  for(float r : {0.2f, 0.5f})
  {
    run(r, 0.5f, 2);
    const bool dense = std::fabs(g_out[0] - g_out[1]) < 1e-6f;
    const bool air   = std::fabs(g_out[2] - g_out[3]) > 1e-3f;
    std::printf("  roughness %.2f   denser side %.5f | %.5f   air side %.5f | %.5f   %s\n", r, g_out[0], g_out[1],
                g_out[2], g_out[3], dense && air ? "ok" : "FAIL");
    fails += (dense && air) ? 0 : 1;
  }
  std::printf("== The diffuse color: a metal (diffuse color 0.1 | base color 0.8) is the same, the dielectric's diffuse scales with it\n");
  for(float r : {0.5f, 0.8f})
  {
    run(r, 0.5f, 3);
    const bool metal = std::fabs(g_out[0] - g_out[1]) < 1e-6f;
    const bool diff  = std::fabs(g_out[2] / g_out[3] - 0.1f / 0.8f) < 1e-3f;
    std::printf("  roughness %.2f   metal %.5f | %.5f   dielectric %.5f | %.5f (ratio %.4f, 0.125 expected)   %s\n", r,
                g_out[0], g_out[1], g_out[2], g_out[3], g_out[2] / g_out[3], metal && diff ? "ok" : "FAIL");
    fails += (metal && diff) ? 0 : 1;
  }
  std::printf("\n%s (%d failed checks)\n", fails ? "FAILED" : "PASSED", fails);
  return fails ? 1 : 0;
}

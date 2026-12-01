// Host side of bsdf_sample_test.slang: runs the lobe, mixture and furnace checks and compares with tolerances.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: Apache-2.0
#include BSDF_TEST_GENERATED
#include <cmath>
#include <cstdio>
#include <initializer_list>

enum
{
  LOBE,
  MIX,
  FURNACE,
  GLASS,
  AMBIENT,
  DIRECTIONS,
  MIRROR
};

static float g_in[8], g_out[32];
static void  run(int kind, float a = 0, float b = 0, float c = 0, float d = 0)
{
  g_in[0] = float(kind);
  g_in[1] = a;
  g_in[2] = b;
  g_in[3] = c;
  g_in[4] = d;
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

static const char* kPreset[] = {"dielectric",
                                "metal",
                                "metallic 0.5",
                                "ior 1.8, specular color",
                                "specular color above 1",
                                "coat, Nc == N",
                                "coat, Nc tilted",
                                "coat over ior 1.8",
                                "sheen r = 0.5",
                                "sheen r = 0.15",
                                "diffuse transmission",
                                "all layers",
                                "anisotropy",
                                "retroreflection, metal",
                                "retroreflection, dielectric",
                                "ior 0",
                                "transmission, thin-walled",
                                "transmission, volume 1 -> 1.5",
                                "iridescence",
                                "leaving glass, specular 0.6",
                                "glass into water",
                                "transmission + diffuse trans.",
                                "metal + transmission",
                                "coat + sheen over transmission",
                                "aniso + retro + iridescence",
                                "iridescence + specular + coat",
                                "thin transmission, ior 2.4",
                                "film reflectance above 1",
                                "sheen r = 1.0",
                                "specular 0, mirror coat",
                                "specular 0, rough coat",
                                "leaving glass, specular 0"};
static const char* kLobe[]   = {"coat", "sheen", "ggx", "btdf", "diffuse transmission", "diffuse"};
static const float kViewZ[4] = {0.95f, 0.5f, 0.15f, 0.15f};  // the fourth looks from the side a tilted coat faces away from
static const int kPresets = 32;
// The declared bounds of section 6, absolute, on a furnace of radiance 1 (CONFORMANCE.md, AMB-*). The rasterizer's diffuse reflection takes
// what the specular's albedo leaves where the lobe takes 1 - F(V.H) per direction (measured: 0.08 at most, at a grazing view), and its
// specular transmission takes the GGX albedo for the BTDF's own, which differs by the separable masking (0.053 at most, a glass of index
// 2.4). Everything else is exact: the quadrature's own error is 2e-3.
static const float kAmbientReflect  = 0.09f;
static const float kAmbientTransmit = 0.06f;
static const float kAmbientExact    = 2e-3f;

// Tolerances. The samplers are Monte Carlo with 200000 samples: a mean is good to a few per cent, a histogram cell to
// its Poisson noise (a deviation above 5.5 standard deviations over 256 cells is a mismatch, not luck). The quadrature
// is a 1800 x 288 midpoint rule in double precision. No tolerance is raised to make a check pass.
int main()
{
  int  fails = 0;
  auto check = [&fails](bool ok, const char* what) {
    if(!ok)
    {
      ++fails;
      std::printf("   FAIL: %s\n", what);
    }
  };
  auto meanOk = [](float mc, float quad) { return std::fabs(mc - quad) <= 0.02f * std::fabs(quad) + 2e-3f; };

  std::printf("== 1. One lobe at a time: int(pdf) | share not absorbed | histogram deviation (sigma) | mean(rgb) of value integral vs sampled\n");
  for(int p = 0; p < kPresets; ++p)
  {
    if(p == 13 || p == 14 || p == 24)  // retroreflection: the sampler mixes two branches, tested as a whole in 2
      continue;
    for(int v = 0; v < 4; ++v)
      for(int g = 0; g < 6; ++g)
      {
        run(LOBE, float(p), float(v), float(g));
        if(!(g_out[9] > 0.0f))
          continue;  // the lobe is never picked for this material and view
        const float qv = (g_out[3] + g_out[4] + g_out[5]) / 3, mv = (g_out[6] + g_out[7] + g_out[8]) / 3;
        std::printf("  %-30s v%d %-21s sel %.3f   %.4f | %.4f | %4.1f | %.4f vs %.4f | max weight %.1f\n", kPreset[p],
                    v, kLobe[g], g_out[9], g_out[0], g_out[1], g_out[2], qv, mv, g_out[10]);
        check(g_out[0] < 1.002f, "the pdf integrates to more than 1");
        check(std::fabs(g_out[1] - g_out[0]) < 4e-3f,
              "the share of samples that are not absorbed differs from the integral of the pdf: the pdf is not the sampling density");
        check(g_out[2] < 5.5f, "the histogram of the sampled directions differs from the pdf");
        for(int c = 0; c < 3; ++c)
          check(meanOk(g_out[6 + c], g_out[3 + c]), "the sampled weights do not add up to the integral of the lobe's value");
      }
  }

  std::printf("== 2. The whole sampler: int(evaluate) | mean weight | MIS sum | int(mixture pdf) | share not absorbed | delta light | min selection\n");
  for(int p = 0; p < kPresets; ++p)
    for(int v = 0; v < 4; ++v)
    {
      if(p == 29)  // a coat of alpha 0.01: the global quadrature of this check does not resolve it; its lobes are checked in 1 on a local one
        continue;
      run(MIX, float(p), float(v));
      std::printf("  %-30s v%d %.4f | %.4f | %.4f | %.4f | %.4f | %.1e | %.3f\n", kPreset[p], v,
                  (g_out[0] + g_out[1] + g_out[2]) / 3, (g_out[3] + g_out[4] + g_out[5]) / 3,
                  (g_out[6] + g_out[7] + g_out[8]) / 3, g_out[9], g_out[10], g_out[11], g_out[12]);
      for(int c = 0; c < 3; ++c)
      {
        check(meanOk(g_out[3 + c], g_out[c]), "the mean weight of the sampler differs from the integral of the BSDF");
        check(meanOk(g_out[6 + c], g_out[c]), "the light-side and BSDF-side MIS weights do not add up to the integral of the BSDF");
      }
      check(std::fabs(g_out[9] - g_out[10]) < 4e-3f,
            "the integral of the mixture pdf differs from the share of samples that are not absorbed");
      check(g_out[11] < 1e-5f, "evaluateMis with a delta light differs from evaluate");
      check(g_out[12] >= 0.0f, "a selection probability is negative");
      check(g_out[13] < 5.5f, "the directions of the whole sampler differ from the mixture pdf (the lobes or the retroreflection branches are mixed with the wrong probabilities)");
    }

  std::printf("== 3. White furnace, metal with baseColor 1 and the exact albedo E: E | int(evaluate) | mean weight\n");
  for(float r : {0.3f, 0.5f, 0.8f, 1.0f})
    for(int v = 0; v < 3; ++v)
    {
      run(FURNACE, r, float(v));
      std::printf("  roughness %.1f  NdotV %.2f   %.4f | %.4f | %.4f\n", r, kViewZ[v], g_out[2], g_out[0], g_out[1]);
      check(std::fabs(g_out[0] - 1.0f) < 0.01f, "the compensated albedo is not 1");
      check(std::fabs(g_out[1] - 1.0f) < 0.012f, "the sampler's albedo is not 1");
    }

  std::printf("== 4. White furnace through a clear dielectric boundary, reflection plus transmission: albedo | share not absorbed | int(evaluate) | share delta\n");
  static const char* kGlass[] = {"entering glass 1 -> 1.5", "leaving glass 1.5 -> 1", "glass into water 1.5 -> 1.33", "same index 1 -> 1"};
  for(int w = 0; w < 4; ++w)
    for(float r : {0.0014f, 0.2f})
      for(int v = 0; v < 3; ++v)
      {
        run(GLASS, float(w), r, float(v), 1.0f);
        std::printf("  %-28s roughness %.4f NdotV %.2f   %.4f | %.4f | %.4f | %.4f\n", kGlass[w], r, kViewZ[v],
                    g_out[0], g_out[1], g_out[2], g_out[3]);
        const float lo = r < 0.01f ? 0.97f : 0.9f;  // a rough boundary loses what masking takes; there is no multiple scattering in the BTDF
        check(g_out[0] > lo && g_out[0] < 1.02f,
              "a clear dielectric boundary does not conserve energy: the sampler's albedo, reflection plus transmission, is not 1");
      }

  // Between two media of the same index the light goes straight through: a delta of the share 1 - F(N.V) (Schlick with f0 = 0, f90 = 1, the
  // reflection takes the rest), carrying the tint, in the direction -V. Numbers that do not come from the sampler.
  std::printf("== 5. Same index: share of the delta (expected 1 - F) | its mean weight (the tint) | largest distance of its direction from -V\n");
  for(float tint : {1.0f, 0.5f})
    for(int v = 0; v < 3; ++v)
    {
      run(GLASS, 3.0f, 0.0014f, float(v), tint);
      const float F = std::pow(1.0f - kViewZ[v], 5.0f);
      std::printf("  tint %.1f NdotV %.2f   %.4f (%.4f) | %.4f | %.1e\n", tint, kViewZ[v], g_out[3], 1.0f - F, g_out[4], g_out[5]);
      check(std::fabs(g_out[3] - (1.0f - F)) < 0.01f,
            "the straight transmission of a same-index boundary does not take the share 1 - F(N.V)");
      // The weight is the lobe's value over its selection probability: the tint times (1 - F) over (1 - the specular share), and the
      // share has a floor (kMinSpecularShare, 0.01) where F is smaller, so it is the tint only at grazing views.
      const float expectedWeight = tint * (1.0f - F) / (1.0f - std::fmax(F, 0.01f));
      check(std::fabs(g_out[4] - expectedWeight) < 1e-3f, "the straight transmission does not carry the tint of the base color");
      check(g_out[5] < 1e-5f, "the straight transmission does not go in the direction -V");
    }

  std::printf("== 6. The rasterizer's light in a white furnace, the albedos of the tables exact: reflecting lobes (integral | bsdf::ambient | deviation) | transmitting lobes (integral | what ambient adds with 1 behind it | deviation)\n");
  for(int p = 0; p < kPresets; ++p)
    for(int v = 0; v < 4; ++v)
    {
      if(p == 19 || p == 20 || p == 29 || p == 31)  // the rasterizer looks from the air, and the mirror coat is not resolved by the quadrature
        continue;
      run(AMBIENT, float(p), float(v));
      float qr = 0, ar = 0, qt = 0, at = 0, dr = 0, dt = 0;
      for(int c = 0; c < 3; ++c)
      {
        qr += g_out[c] / 3;
        ar += g_out[3 + c] / 3;
        qt += g_out[6 + c] / 3;
        at += g_out[9 + c] / 3;
        dr = std::fmax(dr, std::fabs(g_out[3 + c] - g_out[c]));
        dt = std::fmax(dt, std::fabs(g_out[9 + c] - g_out[6 + c]));
      }
      std::printf("  %-30s v%d   %.4f | %.4f | %+.4f   %.4f | %.4f | %+.4f\n", kPreset[p], v, qr, ar, dr, qt, at, dt);
      check(dr <= kAmbientReflect,
            "the rasterizer's light on the reflecting lobes differs from their integral by more than the declared bound");
      check(dt <= kAmbientTransmit,
            "the rasterizer's light on the transmitting lobes differs from their integral by more than the declared bound");
      // No dielectric diffuse in these (a metal, a clear glass, a material without specular): there the closed form is the integral of the
      // reflecting lobes, with the Fresnel, the multiple scattering, the coat and the retroreflection in it
      if(p == 1 || p == 13 || p == 15 || p == 22 || p == 26 || p == 30)
        check(dr <= kAmbientExact, "the closed form of a metal's or a coat's light is not the integral of its lobes");
      // The diffuse transmission is a cosine lobe under a weight that depends on the view alone: exact
      if(p == 10 || p == 11)
        check(dt <= kAmbientExact, "the closed form of the diffuse transmission is not the integral of its lobe");
    }

  std::printf("== 7. The direction each lobe of the rasterizer's light looks along, against the specification's recipe: largest difference over the three components\n");
  static const char* kDir[] = {"isotropic metal",
                               "retroreflection 0.5",
                               "anisotropy 0.6",
                               "metal under a tilted coat",
                               "diffuse and diffuse transmission",
                               "sheen over a tilted coat",
                               "thin-film glass"};
  for(int w = 0; w < 7; ++w)
    for(int v = 0; v < 4; ++v)  // the fourth view looks from behind the tilted coat's plane
    {
      if(v == 3 && w != 3 && w != 5)
        continue;
      run(DIRECTIONS, float(w), float(v));
      float d = 0;
      for(int c = 0; c < 3; ++c)
        d = std::fmax(d, std::fabs(g_out[c] - g_out[3 + c]));
      std::printf("  %-32s v%d   (%+.4f %+.4f %+.4f) vs (%+.4f %+.4f %+.4f)   %.1e\n", kDir[w], v, g_out[0], g_out[1],
                  g_out[2], g_out[3], g_out[4], g_out[5], d);
      check(d < 3e-3f, "the environment is looked up along another direction, or weighed differently, than the recipe says");
    }

  std::printf("== 8. bsdf::isMirror (every lobe a near mirror: alpha below %.0e), and the share of the albedo a light sample would add: expected | got | share\n",
              1e-3);
  static const char* kMirrorName[] = {"clear glass",
                                      "glass, alpha 0.01",
                                      "smooth plastic (diffuse base)",
                                      "mirror metal",
                                      "metal, rough coat",
                                      "metal, mirror coat",
                                      "metal with sheen",
                                      "glass with diffuse transmission",
                                      "half transmissive smooth glass",
                                      "anisotropic, one alpha 0.01",
                                      "alpha at the threshold",
                                      "alpha just below it",
                                      "metal, faint rough coat",
                                      "roughness 0 through makeMaterial"};
  static const bool  kMirrorWant[] = {true, false, false, true,  false, true,  false,
                                      true, false, false, false, true,  false, true};
  for(int id = 0; id < 14; ++id)
    for(int v = 0; v < 2; ++v)
    {
      run(MIRROR, float(id), float(v));
      const bool got = g_out[0] > 0.5f;
      std::printf("  %-32s v%d   %s | %s | albedo %.3f  light share %.1e\n", kMirrorName[id], v,
                  kMirrorWant[id] ? "mirror" : "not", got ? "mirror" : "not", g_out[1], g_out[2]);
      check(got == kMirrorWant[id], "bsdf::isMirror is not the truth table");
      if(id == 6)
        check(g_out[3] <= 1.0f && g_out[4] > 0.0f,
              "without a sheen albedo the base is brightened (sheen scale above 1) or the sheen is never sampled");
      if(id == 13)
        check(g_out[1] > 0.9f, "a mirror made with roughness 0 is absorbed: the albedo should be 1");
      if(got)
        check(g_out[2] < 5e-3f,
              "a light sample would add more than 5e-3 of the albedo to a mirror: its next-event estimation is not wasted");  // 1.5e-3 at the threshold, 1e-6 for a surface the host leaves smooth
    }

  std::printf("\n%s (%d failed checks)\n", fails ? "FAILED" : "PASSED", fails);
  return fails ? 1 : 0;
}

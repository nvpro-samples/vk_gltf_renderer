// Host side of bsdf_math_test.slang: includes the C++ that slangc generated, runs every check, compares with tolerances.
// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
// SPDX-License-Identifier: Apache-2.0
#include BSDF_TEST_GENERATED
#include <cmath>
#include <cstdio>
#include <initializer_list>

// Test ids of bsdf_math_test.slang
enum
{
  GGX,
  G2,
  ANISO,
  FRESNEL,
  REFRACT,
  CHARLIE,
  COSINE,
  SMALL,
  THINFILM,
  VOLUME
};

static float g_in[8], g_out[32];
static void  run(int id, float a = 0, float b = 0, float c = 0, float d = 0)
{
  g_in[0] = float(id);
  g_in[1] = a;
  g_in[2] = b;
  g_in[3] = c;
  g_in[4] = d;
  for(float& o : g_out)
    o = 0;
  GlobalParams_0 g{};  // the generated layout of the shader's global parameters
  g.inBuf_0.data   = g_in;
  g.inBuf_0.count  = 8;
  g.outBuf_0.data  = g_out;
  g.outBuf_0.count = 32;
  ComputeVaryingInput vi{};
  vi.startGroupID = {0, 0, 0};
  vi.endGroupID   = {1, 1, 1};
  computeMain(&vi, nullptr, &g);
}

// Tolerances. The shader runs in float32 and the quadratures in double, so a tolerance is the float32 noise of the
// check measured on this suite, with a margin of a few; for a mean over the fixed 128x128 stratified grid of a
// sampler it is the measured error with a margin. A tolerance is never raised to make a check pass: a failure is
// a deviation from the specification, to be fixed in the shader or recorded in CONFORMANCE.md.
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
  auto near = [](float a, float b, float tol) { return std::fabs(a - b) <= tol; };

  std::printf("== GGX D and visible-normal sampling: int(D h.z) | int(D_V) | |mean h.z - quadrature| | |mean h.x^2 - quadrature| | invalid samples\n");
  const float alphas[][2] = {{0.05f, 0.05f}, {0.25f, 0.25f}, {0.7f, 0.7f}, {1.0f, 1.0f}, {0.2f, 0.6f}, {0.05f, 0.9f}};
  const float cosV[]      = {0.95f, 0.6f, 0.3f, 0.1f};
  for(const auto& a : alphas)
    for(float cv : cosV)
    {
      run(GGX, a[0], a[1], cv);
      std::printf("  alpha (%.2f, %.2f)  cos(theta_v) %.2f   %.5f | %.5f | %.1e | %.1e | %.0f\n", a[0], a[1], cv,
                  g_out[0], g_out[1], g_out[2], g_out[3], g_out[4]);
      check(near(g_out[0], 1.0f, 1e-4f), "D is not normalized: the integral of D(h) h.z is not 1");
      check(near(g_out[1], 1.0f, 1e-4f), "the visible normal density does not integrate to 1");
      check(g_out[2] < 2e-3f, "the mean of h.z of the sampled visible normals differs from the density's");
      check(g_out[3] < 1e-3f, "the mean of h.x^2 of the sampled visible normals differs from the density's");
      check(g_out[4] == 0.0f, "the sampler returned a normal below the surface or facing away from the view");
    }

  std::printf("== Masking-shadowing and visibility against Appendix B (isotropic): max |G2 - G| | max rel V | max rel closed-form V | max rel D\n");
  for(float alpha : {0.05f, 0.25f, 0.5f, 1.0f})
  {
    run(G2, alpha);
    std::printf("  alpha %.2f   %.1e | %.1e | %.1e | %.1e\n", alpha, g_out[0], g_out[1], g_out[2], g_out[3]);
    check(g_out[0] < 2e-6f, "height-correlated G2 differs from the G printed in Appendix B");
    check(g_out[1] < 2e-6f, "G2 / (4 N.L N.V) differs from the visibility printed in Appendix B");
    check(g_out[2] < 2e-6f, "the closed-form visibility differs from the visibility printed in Appendix B");
    check(g_out[3] < 2e-4f, "D differs from the distribution printed in Appendix B");
  }
  run(G2, 0.25f);
  std::printf("  G2(N.V = N.L = 0.6, alpha = 0.25) = %.6f   (closed form: 0.948683)\n", g_out[4]);
  check(near(g_out[4], 0.948683f, 2e-6f), "G2 at the reference point of the document");

  std::printf("== Anisotropic GGX against KHR_materials_anisotropy: max rel D | max rel visibility | alpha mapping\n");
  const float aniso[][2] = {{0.2f, 0.1f}, {0.6f, 0.2f}, {1.0f, 0.05f}, {0.3f, 0.3f}};
  for(const auto& a : aniso)
  {
    run(ANISO, a[0], a[1], a[1], 0.7f);  // the mapping check uses alpha = a[1], strength 0.7
    std::printf("  alpha_t %.2f  alpha_b %.2f   %.1e | %.1e | %.1e\n", a[0], a[1], g_out[0], g_out[1], g_out[2]);
    check(g_out[0] < 1e-5f, "anisotropic D differs from D_GGX_anisotropic of the extension");
    check(g_out[1] < 1e-5f, "anisotropic visibility differs from V_GGX_anisotropic of the extension");
    check(g_out[2] < 1e-6f, "alpha_t != mix(alpha, 1, strength^2) or alpha_b != alpha");
  }

  std::printf("== Fresnel\n");
  run(FRESNEL);
  std::printf("  Schlick vs Appendix B: %.1e   F0(1.5) - 0.04: %.1e   min F at ior 0: %.6f\n", g_out[0], g_out[1], g_out[2]);
  std::printf("  exact at normal incidence vs F0: %.1e   exact vs independent s/p form: %.1e\n", g_out[3], g_out[4]);
  std::printf("  leaving glass: F(cos 0.70) = %.4f (total internal reflection), F(cos 0.80) = %.4f\n", g_out[5], g_out[6]);
  // Informational, not a check: the specification says Schlick "approximates the full Fresnel equations well for an
  // index of refraction in [1.2, 2.2]" without a number. The gap is largest at the low end near grazing.
  std::printf("  (info) max |Schlick - exact| for ior in [1.2, 2.2], up to 80 degrees: %.4f\n", g_out[7]);
  check(g_out[0] < 1e-6f, "Schlick differs from the formula of Appendix B");
  check(g_out[1] < 1e-7f, "the F0 of ior 1.5 is not 0.04");
  check(g_out[2] > 1.0f - 1e-6f, "KHR_materials_ior: ior 0 must make the Fresnel term 1 for every direction");
  check(g_out[3] < 1e-6f, "the exact Fresnel at normal incidence differs from F0");
  check(g_out[4] < 1e-5f, "the exact Fresnel differs from the s/p amplitude form");
  check(g_out[5] == 1.0f, "no total internal reflection past the critical angle");
  check(g_out[6] < 1.0f, "total internal reflection below the critical angle");

  std::printf("== Refraction and half vectors: max Snell error | max |L| - 1 | max H_t error | side violations | TIR mismatches | thin-walled\n");
  run(REFRACT);
  std::printf("  %.1e | %.1e | %.1e | %.0f | %.0f | %.1e\n", g_out[0], g_out[1], g_out[2], g_out[3], g_out[4], g_out[5]);
  check(g_out[0] < 5e-6f, "the refracted direction violates Snell's law");
  check(g_out[1] < 5e-6f, "the refracted or reflected direction is not a unit vector");
  check(g_out[2] < 5e-6f, "the refraction half vector of (V, L) is not the microfacet normal that produced L");
  check(g_out[3] == 0.0f, "the refracted direction is on the same side of the microfacet as V");
  check(g_out[4] == 0.0f, "total internal reflection flag differs from the critical-angle condition");
  check(g_out[5] < 5e-6f, "the thin-walled half vector is not the half vector of V and the mirror image of L");

  std::printf("== Charlie sheen against KHR_materials_sheen: int(D h.z) | max rel D | max rel visibility | |mean h.z - quadrature| | bad visibility | lambda jump at 0.5\n");
  for(float r : {0.05f, 0.15f, 0.3f, 0.5f, 0.8f, 1.0f})
  {
    run(CHARLIE, r);
    std::printf("  sheenRoughness %.2f   %.5f | %.1e | %.1e | %.1e | %.0f | %.1e\n", r, g_out[0], g_out[1], g_out[2],
                g_out[3], g_out[4], g_out[5]);
    check(near(g_out[0], 1.0f, 1e-4f), "the Charlie distribution is not normalized");
    check(g_out[1] < 1e-5f, "Charlie D differs from sheen_distribution of the extension");
    check(g_out[2] < 1e-5f, "Charlie visibility differs from sheen_visibility of the extension");
    check(g_out[3] < 5e-4f, "the sampled mean of h.z differs from the density's");
    check(g_out[4] == 0.0f, "Charlie visibility is not positive and finite");
    check(g_out[5] < 2e-3f, "lambda is discontinuous at cos = 0.5");  // finite difference over +-1e-4: the slope of lambda, not a jump
  }

  std::printf("== Cosine-weighted hemisphere: E[cos] (2/3) | E[cos^2] (1/2) | max ||d| - 1|\n");
  run(COSINE);
  std::printf("  %.5f | %.5f | %.1e\n", g_out[0], g_out[1], g_out[2]);
  check(g_out[2] < 2e-6f, "the cosine-weighted sampler returned a vector that is not a unit vector");
  check(near(g_out[0], 2.0f / 3.0f, 1e-4f), "E[cos] of the cosine-weighted sampler is not 2/3");
  check(near(g_out[1], 0.5f, 1e-4f), "E[cos^2] of the cosine-weighted sampler is not 1/2");

  std::printf("== Volume, dispersion, multiple scattering, retroreflection, frames\n");
  run(SMALL);
  std::printf("  Beer vs c^(x/d): %.1e   default attenuationDistance (infinity): %.1e\n", g_out[0], g_out[1]);
  std::printf("  dispersion spread vs (n-1)/Vd: %.1e   E*M(f0=1) - 1: %.1e   M(f0=0) - 1: %.1e\n", g_out[2], g_out[4], g_out[5]);
  std::printf("  retroreflected view vs reflect(-V, N): %.1e   frames: %.1e   setFrame with a skewed tangent: %.1e\n",
              g_out[6], g_out[7], g_out[8]);
  std::printf("  GGX D at the mirror, alpha 1e-6, vs exact: %.1e   non-finite or absorbed (D, coat value, density, weight, 16 sampled directions): %.0f\n",
              g_out[9], g_out[10]);
  check(g_out[0] < 1e-5f, "Beer's law differs from T(x) = c^(x/d) of KHR_materials_volume");
  check(g_out[1] < 1e-6f, "an infinite attenuation distance must not attenuate");
  check(g_out[2] < 1e-7f, "the dispersion spread differs from n_F - n_C = (n_d - 1) / V_d with dispersion = 20 / V_d");
  check(g_out[3] == 0.0f, "KHR_materials_ior: dispersion must have no effect when ior is 0");
  check(g_out[4] < 1e-6f, "the multiple-scattering factor does not make the albedo of f0 = 1 equal to 1");
  check(g_out[5] < 1e-7f, "the multiple-scattering factor changes a lobe of f0 = 0");
  check(g_out[6] < 1e-6f, "retroreflected view differs from reflect(-V, N)");
  check(g_out[7] < 2e-6f, "a shading frame is not orthonormal and right-handed");
  check(g_out[8] < 1e-5f, "setFrame with a tangent far from perpendicular to the normal gives a frame that is not orthonormal, or a coat normal that is not a unit vector");
  check(g_out[10] == 0.0f,
        "the GGX distribution, or the coat's value, density or MIS weight, is not finite in the mirror direction of a smooth surface (a next-event sample there makes a NaN), or a sampled coat direction is absorbed");
  check(g_out[9] < 1e-4f, "the GGX distribution near the mirror direction of a smooth surface differs from the exact value");

  std::printf("== Iridescence Fresnel against KHR_materials_iridescence: max |difference| | min | max | TIR in the film | NaNs\n");
  run(THINFILM);
  std::printf("  %.1e | %.4f | %.4f | %.4f | %.0f\n", g_out[0], g_out[1], g_out[2], g_out[3], g_out[4]);
  std::printf("  (info) the largest value %.4f is at base F0 #%.0f, film index #%.0f, thickness #%.0f, cosine #%.0f of the grid\n",
              g_out[2], g_out[5], g_out[6], g_out[7], g_out[8]);
  check(g_out[0] < 1e-5f, "the iridescence Fresnel differs from the GLSL of the extension");
  check(g_out[1] >= 0.0f, "negative iridescence Fresnel");
  check(g_out[3] == 1.0f, "total internal reflection in the film must give 1");
  check(g_out[4] == 0.0f, "the iridescence Fresnel is NaN");
  check(g_out[10] == 0.0f,
        "the iridescence Fresnel is NaN for a base F0 of 0.9999, where the guard baseF0 + 0.0001 rounds to 1.0 and the index is infinite");
  check(g_out[9] < 1e-6f, "the iridescence Fresnel at a base F0 of 0.9999 differs from the one at 1.0, which the guard stands in for");
  // The GLSL of the extension clamps only from below, so the reflectance can exceed 1 (max above). The BSDF that
  // consumes it must keep (1 - max3(F)) of the base non-negative: see CONFORMANCE.md, IRI-5.

  std::printf("== Dispersion, phase function, extinction\n");
  run(VOLUME);
  std::printf("  n_F - n_C vs (n_d - 1)/V_d: %.1e   n(lambda_d) - n_d: %.1e   ior 0: %.0e   air: %.0e\n", g_out[0],
              g_out[1], g_out[2], g_out[3]);
  std::printf("  sum of wavelengthToRgb - 1: %.1e   wavelength estimator - 1: %.1e\n", g_out[4], g_out[5]);
  std::printf("  Henyey-Greenstein: int - 1 %.1e   mean cosine - g %.1e   sampled mean cosine - g %.1e\n", g_out[6],
              g_out[7], g_out[8]);
  std::printf("  extinction vs c^(x/d): %.1e   black channel finite: %s\n", g_out[9], g_out[10] == 0.0f ? "yes" : "NO");
  check(g_out[0] < 2e-4f, "the index at F and C does not give n_F - n_C = (n_d - 1) / V_d of KHR_materials_dispersion");
  check(g_out[1] < 3e-5f, "the index at the d line is not the material's");
  check(g_out[2] == 0.0f, "KHR_materials_ior: dispersion must not change an infinite index (ior 0)");
  check(g_out[3] < 1e-7f, "dispersion changed the index of air");
  check(g_out[4] < 5e-3f, "the RGB of the wavelengths does not add up to white");
  check(g_out[5] < 5e-3f, "the sampled wavelength weight is not an unbiased estimate of white");
  check(g_out[6] < 2e-5f, "the Henyey-Greenstein phase function is not normalized");
  check(g_out[7] < 2e-5f, "the mean cosine of the Henyey-Greenstein phase function is not g");
  check(g_out[8] < 2e-4f, "the sampled Henyey-Greenstein directions do not have the mean cosine g");
  check(g_out[9] < 1e-5f, "the extinction coefficient differs from T(x) = c^(x/d)");
  check(g_out[10] == 0.0f, "a black attenuation color gives an infinite extinction");
  check(g_out[18] < 1e-3f,
        "the extinction coefficient changes a valid medium: a dark attenuation color (0.0001) or a very small attenuation distance (1e-8) must give T(x) = c^(x/d)");
  std::printf("  wavelength rule: wrong cases %.0f   takeWavelength against the wavelength and its tint: %.1e\n",
              g_out[11], g_out[12]);
  check(g_out[11] == 0.0f,
        "needsWavelength: dispersive volume glass without a wavelength must take one; a path that carries one, thin-walled glass and a material without dispersion must not");
  check(g_out[12] < 1e-6f, "takeWavelength does not set the wavelength from xi and tint the transmission lobe by its weight");
  std::printf("  denser-side Fresnel, eta (1.5, 1), V.z 0.735: dispersive %.4f   plain %.4f   no wavelength %.4f   specular share f90=1: %.4f   f0=f90=0: %.4f\n",
              g_out[13], g_out[14], g_out[15], g_out[16], g_out[17]);
  check(g_out[13] < 1.0f, "dielectricFresnel returns total internal reflection where the dispersive refraction passes: it must test with transmissionEta");
  check(g_out[14] == 1.0f,
        "dielectricFresnel must return total internal reflection on the denser side past the critical angle without dispersion");
  check(g_out[15] == 1.0f,
        "a dispersive material on a path with no wavelength must keep the material's index for total internal reflection");
  check(g_out[16] > 0.0f, "makeView gives the sampler no share of a dielectric specular that reflects (f0 = 0, f90 = 1 at V = N)");
  check(g_out[17] == 0.0f, "makeView must give the specular no share when it cannot reflect (f0 = f90 = 0)");

  std::printf("\n%s (%d failed checks)\n", fails ? "FAILED" : "PASSED", fails);
  return fails ? 1 : 0;
}

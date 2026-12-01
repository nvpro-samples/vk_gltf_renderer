/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Conformance tests of shaders/bsdf/bsdf_math.h.slang and bsdf_thin_film.h.slang against the glTF 2.0
// specification (Appendix B and the KHR_materials_* extensions, texts of KhronosGroup/glTF commit af9ae98).
// Compiled to C++ by slangc and run on the CPU: see run_tests.py. No GPU is needed.
//
// The functions under test are never compared with themselves. Each check uses one of
//   - a transcription of the specification's own formulas or GLSL, written below in the `spec_` section
//     from the specification text and sharing no code with the shader;
//   - a mathematical identity (normalization of a distribution, Snell's law, the pdf of a sampler);
//   - a quadrature: a fine midpoint sum over the hemisphere in double precision.
// The traceability from specification clause to check is tests/bsdf/CONFORMANCE.md.

#include "bsdf/bsdf.h.slang"
#include "bsdf/bsdf_sample.h.slang"
#include "bsdf/bsdf_math.h.slang"
#include "bsdf/bsdf_thin_film.h.slang"
#include "bsdf/bsdf_volume.h.slang"
#include "bsdf/bsdf_dispersion.h.slang"

RWStructuredBuffer<float> inBuf;
RWStructuredBuffer<float> outBuf;

using namespace bsdf;

#define TEST_GGX 0
#define TEST_G2 1
#define TEST_ANISO 2
#define TEST_FRESNEL 3
#define TEST_REFRACT 4
#define TEST_CHARLIE 5
#define TEST_COSINE 6
#define TEST_SMALL 7
#define TEST_THINFILM 8
#define TEST_VOLUME 9

// ------------------------------------------------------------------------------------------------
// The specification, transcribed (glTF 2.0 Appendix B; KHR_materials_sheen, _anisotropy, _iridescence)
// ------------------------------------------------------------------------------------------------
static const float SPEC_PI = 3.14159265358979323846;

float spec_chi(float x)
{
  return x > 0.0 ? 1.0 : 0.0;
}

// Appendix B, "Specular BRDF": D = alpha^2 chi+(N.H) / (pi ((N.H)^2 (alpha^2 - 1) + 1)^2)
float spec_D_GGX(float NdotH, float alpha)
{
  float a2 = alpha * alpha;
  float d  = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 * spec_chi(NdotH) / (SPEC_PI * d * d);
}

// Appendix B: the height-correlated Smith joint masking-shadowing function G
float spec_G(float NdotL, float NdotV, float HdotL, float HdotV, float alpha)
{
  float a2 = alpha * alpha;
  return 2.0 * abs(NdotL) * abs(NdotV) * spec_chi(HdotL) * spec_chi(HdotV)
         / (abs(NdotV) * sqrt(a2 + (1.0 - a2) * NdotL * NdotL) + abs(NdotL) * sqrt(a2 + (1.0 - a2) * NdotV * NdotV));
}

// Appendix B: the visibility function, nu = G / (4 |N.L| |N.V|), in its simplified form
float spec_V_GGX(float NdotL, float NdotV, float HdotL, float HdotV, float alpha)
{
  float a2 = alpha * alpha;
  return spec_chi(HdotL) * spec_chi(HdotV)
         / (2.0 * (abs(NdotV) * sqrt(a2 + (1.0 - a2) * NdotL * NdotL) + abs(NdotL) * sqrt(a2 + (1.0 - a2) * NdotV * NdotV)));
}

// KHR_materials_anisotropy, "Implementation"
float spec_D_GGX_anisotropic(float NdotH, float TdotH, float BdotH, float at, float ab)
{
  float  a2 = at * ab;
  float3 f  = float3(ab * TdotH, at * BdotH, a2 * NdotH);
  float  w2 = a2 / dot(f, f);
  return a2 * w2 * w2 / SPEC_PI;
}
float spec_V_GGX_anisotropic(float NdotL, float NdotV, float BdotV, float TdotV, float TdotL, float BdotL, float at, float ab)
{
  float GGXV = NdotL * length(float3(at * TdotV, ab * BdotV, NdotV));
  float GGXL = NdotV * length(float3(at * TdotL, ab * BdotL, NdotL));
  float v    = 0.5 / (GGXV + GGXL);
  return clamp(v, 0.0, 1.0);
}

// KHR_materials_sheen, "Implementation Notes" (Charlie distribution and visibility)
float spec_sheen_distribution(float sheenRoughness, float NdotH)
{
  float alpha_g = sheenRoughness * sheenRoughness;
  float inv_r   = 1.0 / alpha_g;
  float cos2h   = NdotH * NdotH;
  float sin2h   = 1.0 - cos2h;
  return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * SPEC_PI);
}
float spec_sheen_l(float x, float alpha_g)
{
  float one_minus_alpha_sq = (1.0 - alpha_g) * (1.0 - alpha_g);
  float a                  = lerp(21.5473, 25.3245, one_minus_alpha_sq);
  float b                  = lerp(3.82987, 3.32435, one_minus_alpha_sq);
  float c                  = lerp(0.19823, 0.16801, one_minus_alpha_sq);
  float d                  = lerp(-1.97760, -1.27393, one_minus_alpha_sq);
  float e                  = lerp(-4.32054, -4.85967, one_minus_alpha_sq);
  return a / (1.0 + b * pow(x, c)) + d * x + e;
}
float spec_lambda_sheen(float cos_theta, float alpha_g)
{
  return abs(cos_theta) < 0.5 ? exp(spec_sheen_l(cos_theta, alpha_g)) :
                                exp(2.0 * spec_sheen_l(0.5, alpha_g) - spec_sheen_l(1.0 - cos_theta, alpha_g));
}
float spec_sheen_visibility(float sheenRoughness, float NdotV, float NdotL)
{
  float alpha_g = sheenRoughness * sheenRoughness;
  return 1.0 / ((1.0 + spec_lambda_sheen(NdotV, alpha_g) + spec_lambda_sheen(NdotL, alpha_g)) * (4.0 * NdotV * NdotL));
}

// An independent form of the exact Fresnel equations: Snell's law for the refracted cosine, then the s and p
// amplitudes (n1 incident side, n2 transmitted side).
float spec_fresnel_exact(float cosI, float n1, float n2)
{
  float sinI = sqrt(max(0.0, 1.0 - cosI * cosI));
  float sinT = n1 / n2 * sinI;
  if(sinT >= 1.0)
    return 1.0;
  float cosT = sqrt(1.0 - sinT * sinT);
  float rs   = (n1 * cosI - n2 * cosT) / (n1 * cosI + n2 * cosT);
  float rp   = (n1 * cosT - n2 * cosI) / (n1 * cosT + n2 * cosI);
  return 0.5 * (rs * rs + rp * rp);
}

// KHR_materials_iridescence, "Iridescence Fresnel" (the GLSL of the extension)
float spec_F_Schlick1(float f0, float cosTheta)
{
  return f0 + (1.0 - f0) * pow(1.0 - cosTheta, 5.0);
}
float3 spec_F_Schlick3(float3 f0, float cosTheta)
{
  return f0 + (float3(1.0) - f0) * pow(1.0 - cosTheta, 5.0);
}
float spec_IorToFresnel0(float transmittedIor, float incidentIor)
{
  return pow((transmittedIor - incidentIor) / (transmittedIor + incidentIor), 2.0);
}
float3 spec_IorToFresnel0_v(float3 transmittedIor, float incidentIor)
{
  float3 q = (transmittedIor - float3(incidentIor)) / (transmittedIor + float3(incidentIor));
  return q * q;
}
float3 spec_Fresnel0ToIor(float3 F0)
{
  float3 sqrtF0 = sqrt(F0);
  return (float3(1.0) + sqrtF0) / (float3(1.0) - sqrtF0);
}
float spec_sq(float x)
{
  return x * x;
}
float3 spec_evalSensitivity(float OPD, float3 shift)
{
  float  phase = 2.0 * SPEC_PI * OPD * 1.0e-9;
  float3 val   = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
  float3 pos   = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
  float3 vr    = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);

  float3 xyz = val * sqrt(2.0 * SPEC_PI * vr) * cos(pos * phase + shift) * exp(-spec_sq(phase) * vr);
  xyz.x += 9.7470e-14 * sqrt(2.0 * SPEC_PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift[0]) * exp(-4.5282e+09 * spec_sq(phase));
  xyz /= 1.0685e-7;

  // GLSL: mat3 XYZ_TO_REC709 = mat3(3.2404542, -0.9692660, 0.0556434, -1.5371385, 1.8760108, -0.2040259,
  //                                 -0.4985314, 0.0415560, 1.0572252);  (column-major)
  float3 col0 = float3(3.2404542, -0.9692660, 0.0556434);
  float3 col1 = float3(-1.5371385, 1.8760108, -0.2040259);
  float3 col2 = float3(-0.4985314, 0.0415560, 1.0572252);
  return col0 * xyz.x + col1 * xyz.y + col2 * xyz.z;
}
float3 spec_iridescent_fresnel(float outsideIor, float iridescenceIor, float3 baseF0, float iridescenceThickness, float cosTheta1)
{
  float3 F_iridescence = float3(0.0);

  // First interface
  float R0   = spec_IorToFresnel0(iridescenceIor, outsideIor);
  float R12  = spec_F_Schlick1(R0, cosTheta1);
  float T121 = 1.0 - R12;

  float sinTheta2Sq = pow(outsideIor / iridescenceIor, 2.0) * (1.0 - pow(cosTheta1, 2.0));
  float cosTheta2Sq = 1.0 - sinTheta2Sq;
  if(cosTheta2Sq < 0.0)
    return float3(1.0);
  float cosTheta2 = sqrt(cosTheta2Sq);

  // Second interface
  float3 baseIor = spec_Fresnel0ToIor(baseF0 + 0.0001);
  float3 R1      = spec_IorToFresnel0_v(baseIor, iridescenceIor);
  float3 R23     = spec_F_Schlick3(R1, cosTheta2);

  // Phase shift
  float OPD   = 2.0 * iridescenceIor * iridescenceThickness * cosTheta2;
  float phi12 = 0.0;
  if(iridescenceIor < outsideIor)
    phi12 = SPEC_PI;
  float  phi21 = SPEC_PI - phi12;
  float3 phi23 = float3(0.0);
  if(baseIor[0] < iridescenceIor)
    phi23[0] = SPEC_PI;
  if(baseIor[1] < iridescenceIor)
    phi23[1] = SPEC_PI;
  if(baseIor[2] < iridescenceIor)
    phi23[2] = SPEC_PI;
  float3 phi = float3(phi21) + phi23;

  // Compound terms
  float3 R123 = clamp(R12 * R23, float3(1e-5), float3(0.9999));
  float3 r123 = sqrt(R123);
  float3 Rs   = spec_sq(T121) * R23 / (float3(1.0) - R123);

  // Reflectance term for m = 0 (DC term amplitude)
  float3 C0 = R12 + Rs;
  float3 I  = C0;

  // Reflectance term for m > 0 (pairs of diracs)
  float3 Cm = Rs - T121;
  for(int m = 1; m <= 2; ++m)
  {
    Cm *= r123;
    float3 Sm = 2.0 * spec_evalSensitivity(float(m) * OPD, float(m) * phi);
    I += Cm * Sm;
  }

  F_iridescence = max(I, float3(0.0));
  return F_iridescence;
}

// ------------------------------------------------------------------------------------------------
// Helpers
// ------------------------------------------------------------------------------------------------
float3 dirFromCos(float cosT, float phi)
{
  float s = sqrt(max(0.0, 1.0 - cosT * cosT));
  return float3(s * cos(phi), s * sin(phi), cosT);
}

// Sums of a distribution over the upper hemisphere (midpoint rule in theta and phi, double precision).
struct GgxSums
{
  double dNorm;     // integral of D(h) h.z
  double vndfNorm;  // integral of D_V(h)
  double vndfHz;    // integral of D_V(h) h.z
  double vndfHx2;   // integral of D_V(h) h.x^2
};

GgxSums integrateGgx(float2 alpha, float3 v)
{
  const int NT = 2048;
  const int NP = 256;
  GgxSums   s  = {};
  double    dt = 0.5 * 3.14159265358979323846 / NT;
  double    dp = 2.0 * 3.14159265358979323846 / NP;
  for(int i = 0; i < NT; ++i)
  {
    double th = (double(i) + 0.5) * dt;
    float  st = float(sin(th));
    float  ct = float(cos(th));
    for(int j = 0; j < NP; ++j)
    {
      float  ph = float((double(j) + 0.5) * dp);
      float3 h  = float3(st * cos(ph), st * sin(ph), ct);
      double w  = double(st) * dt * dp;
      s.dNorm += double(ggxD(alpha, h)) * double(h.z) * w;
      double dv = double(ggxVndfPdf(alpha, v, h));
      s.vndfNorm += dv * w;
      s.vndfHz += dv * double(h.z) * w;
      s.vndfHx2 += dv * double(h.x * h.x) * w;
    }
  }
  return s;
}

// ------------------------------------------------------------------------------------------------
// Tests
// ------------------------------------------------------------------------------------------------

// GGX distribution of visible normals: D normalized, D_V normalized, the sampler's mean against the quadrature.
// in: alpha_x, alpha_y, cos(theta_v)
void testGgx(float ax, float ay, float cosV)
{
  const float2 alpha = float2(ax, ay);
  const float3 v     = dirFromCos(cosV, 0.4);
  GgxSums      q     = integrateGgx(alpha, v);

  const int N      = 128;
  double    meanHz = 0.0, meanHx2 = 0.0;
  int       invalid = 0;
  for(int a = 0; a < N; ++a)
    for(int b = 0; b < N; ++b)
    {
      float3 h = ggxSampleVndf(alpha, v, float2((a + 0.5) / N, (b + 0.5) / N));
      if(!(h.z > 0.0) || dot(v, h) < -1e-6 || abs(length(h) - 1.0) > 1e-4)
        ++invalid;
      meanHz += double(h.z);
      meanHx2 += double(h.x * h.x);
    }
  meanHz /= N * N;
  meanHx2 /= N * N;

  outBuf[0] = float(q.dNorm);
  outBuf[1] = float(q.vndfNorm);
  outBuf[2] = float(abs(meanHz - q.vndfHz));
  outBuf[3] = float(abs(meanHx2 - q.vndfHx2));
  outBuf[4] = float(invalid);
}

// The masking-shadowing and visibility against Appendix B, isotropic. in: alpha
void testG2(float alpha)
{
  float       maxG = 0, maxV = 0, maxVc = 0, maxD = 0;
  const float cosv[9] = { 0.99, 0.9, 0.75, 0.6, 0.45, 0.3, 0.15, 0.05, 0.01 };
  const float phis[4] = { 0.0, 1.0, 2.2, 3.14159265 };
  for(int i = 0; i < 9; ++i)
    for(int j = 0; j < 9; ++j)
      for(int k = 0; k < 4; ++k)
      {
        float3 V     = dirFromCos(cosv[i], 0.0);
        float3 L     = dirFromCos(cosv[j], phis[k]);
        float3 H     = normalize(V + L);
        float  NdotV = V.z, NdotL = L.z, HdotL = dot(H, L), HdotV = dot(H, V);

        float g2 = ggxG2(float2(alpha), V, L);
        maxG     = max(maxG, abs(g2 - spec_G(NdotL, NdotV, HdotL, HdotV, alpha)));

        float vis = spec_V_GGX(NdotL, NdotV, HdotL, HdotV, alpha);
        maxV      = max(maxV, abs(g2 / (4.0 * NdotL * NdotV) - vis) / vis);
        maxVc     = max(maxVc, abs(ggxVisibility(alpha, NdotV, NdotL) - vis) / vis);

        float d = spec_D_GGX(H.z, alpha);
        maxD    = max(maxD, abs(ggxD(float2(alpha), H) - d) / d);
      }
  outBuf[0] = maxG;
  outBuf[1] = maxV;
  outBuf[2] = maxVc;
  outBuf[3] = maxD;
  // The height-correlated Smith G2 at N.V = N.L = 0.6, alpha = 0.25
  float3 V  = dirFromCos(0.6, 0.0);
  outBuf[4] = ggxG2(float2(0.25), V, V);
}

// The anisotropic D and visibility against the KHR_materials_anisotropy GLSL; the alpha mapping. in: at, ab, alpha, strength
void testAniso(float at, float ab, float alpha, float strength)
{
  float       maxD = 0, maxV = 0;
  const float cosv[4] = { 0.9, 0.6, 0.3, 0.1 };
  const float phis[5] = { 0.0, 0.7, 1.9, 3.5, 5.0 };
  for(int i = 0; i < 4; ++i)
    for(int a = 0; a < 5; ++a)
      for(int j = 0; j < 4; ++j)
        for(int b = 0; b < 5; ++b)
        {
          float3 V = dirFromCos(cosv[i], phis[a]);
          float3 L = dirFromCos(cosv[j], phis[b]);
          float3 H = normalize(V + L);

          float d = spec_D_GGX_anisotropic(H.z, H.x, H.y, at, ab);
          maxD    = max(maxD, abs(ggxD(float2(at, ab), H) - d) / d);

          float vis = spec_V_GGX_anisotropic(L.z, V.z, V.y, V.x, L.x, L.y, at, ab);
          if(vis < 1.0)  // the specification clamps the visibility to [0, 1]
            maxV = max(maxV, abs(ggxG2(float2(at, ab), V, L) / (4.0 * L.z * V.z) - vis) / vis);
        }
  outBuf[0] = maxD;
  outBuf[1] = maxV;
  // directionAlphaRoughness = mix(materialAlphaRoughness, 1.0, strength^2); the other direction keeps alpha
  float2 aa = anisotropicAlpha(alpha, strength);
  outBuf[2] = abs(aa.x - (alpha * (1.0 - strength * strength) + 1.0 * strength * strength)) + abs(aa.y - alpha);
}

// Fresnel: Schlick against Appendix B, the exact equations against an independent form, KHR_materials_ior.
void testFresnel()
{
  const float f0s[4]     = { 0.0, 0.04, 0.5, 1.0 };
  float       maxSchlick = 0;
  for(int i = 0; i < 4; ++i)
    for(int k = 0; k <= 20; ++k)
    {
      float c    = k / 20.0;
      float s    = f0s[i] + (1.0 - f0s[i]) * pow(1.0 - c, 5.0);  // Appendix B: F = f0 + (1 - f0)(1 - |V.H|)^5
      maxSchlick = max(maxSchlick, abs(schlick(f0s[i], 1.0, c) - s));
    }
  outBuf[0] = maxSchlick;
  outBuf[1] = abs(dielectricF0(1.5) - 0.04);

  // KHR_materials_ior: ior = 0 makes the Fresnel term 1 for every direction. The BSDF forms F0 = dielectricF0(0) = 1 and uses Schlick;
  // the exact Fresnel is not defined at a ratio of 0 (0 / 0 at normal incidence) and nothing evaluates it there.
  float minZero = 2.0;
  for(int k = 0; k <= 20; ++k)
  {
    float c = k / 20.0;
    minZero = min(minZero, schlick(dielectricF0(0.0), 1.0, c));
  }
  outBuf[2] = minZero;

  const float etas[7]   = { 1.2, 1.33, 1.5, 1.8, 2.2, 1.0 / 1.5, 1.0 / 1.33 };
  float       maxNormal = 0, maxExact = 0, maxSchlickVsExact = 0;
  for(int e = 0; e < 7; ++e)
  {
    maxNormal = max(maxNormal, abs(fresnelDielectric(1.0, etas[e]) - dielectricF0(etas[e])));
    for(int k = 0; k <= 100; ++k)
    {
      float c  = k / 100.0;
      maxExact = max(maxExact, abs(fresnelDielectric(c, etas[e]) - spec_fresnel_exact(c, 1.0, etas[e])));
      // "The Schlick Fresnel approximates the full Fresnel equations well for an index of refraction in [1.2, 2.2]"
      if(etas[e] >= 1.2 && c >= 0.1736)  // up to 80 degrees from the normal
        maxSchlickVsExact = max(maxSchlickVsExact, abs(schlick(dielectricF0(etas[e]), 1.0, c) - fresnelDielectric(c, etas[e])));
    }
  }
  outBuf[3] = maxNormal;
  outBuf[4] = maxExact;
  // Leaving glass: total internal reflection beyond the critical angle (cos = sqrt(1 - 1/1.5^2) = 0.745)
  outBuf[5] = fresnelDielectric(0.70, 1.0 / 1.5);
  outBuf[6] = fresnelDielectric(0.80, 1.0 / 1.5);
  outBuf[7] = maxSchlickVsExact;
}

// Refraction and the half vectors against Snell's law and the specification's thin-walled half vector.
void testRefract()
{
  const float2 pairs[5] = { float2(1.0, 1.5), float2(1.5, 1.0), float2(1.0, 1.33), float2(1.5, 1.33), float2(1.33, 1.0) };
  const float  cosv[4] = { 0.95, 0.6, 0.3, 0.1 };
  const float  tilt[4] = { 0.0, 0.1, 0.3, 0.6 };
  const float  azim[3] = { 0.0, 1.5, 3.0 };
  const float3 N       = float3(0, 0, 1);

  float maxSnell = 0, maxLen = 0, maxHt = 0;
  int   sideViolations = 0, tirMismatch = 0;
  for(int p = 0; p < 5; ++p)
    for(int i = 0; i < 4; ++i)
      for(int t = 0; t < 4; ++t)
        for(int a = 0; a < 3; ++a)
        {
          float  etaV = pairs[p].x, etaL = pairs[p].y;
          float3 V = dirFromCos(cosv[i], 0.3);
          float3 H = dirFromCos(cos(tilt[t]), azim[a]);
          float  c = dot(V, H);
          if(c <= 0.0)
            continue;
          Refraction r = refractThrough(V, H, etaV, etaL);
          // total internal reflection iff eta_V sin(theta_V) >= eta_L (Snell's law has no solution)
          bool tirRef = etaV * sqrt(max(0.0, 1.0 - c * c)) >= etaL;
          if(r.tir != tirRef)
            ++tirMismatch;
          maxLen = max(maxLen, abs(length(r.L) - 1.0));
          if(r.tir)
            continue;
          // Snell's law at the microfacet: eta_V sin(theta_V) = eta_L sin(theta_L), both measured from H
          maxSnell = max(maxSnell, abs(etaV * length(cross(V, H)) - etaL * length(cross(r.L, H))));
          if(dot(r.L, H) >= 0.0)
            ++sideViolations;  // the refracted ray must leave on the other side of the microfacet
          if(r.L.z < 0.0)      // L is below the macrosurface: recover the half vector from (V, L)
            maxHt = max(maxHt, length(refractionHalfVector(V, r.L, etaV, etaL, N) - H));
        }
  outBuf[0] = maxSnell;
  outBuf[1] = maxLen;
  outBuf[2] = maxHt;
  outBuf[3] = float(sideViolations);
  outBuf[4] = float(tirMismatch);

  // Thin-walled (KHR_materials_transmission, H_T = normalize(V - 2 (N.L) N + L)): H_T is the half vector of V
  // and the mirror image of L, so reflecting V about it gives that mirror image.
  float maxThin = 0;
  for(int i = 0; i < 4; ++i)
    for(int j = 0; j < 4; ++j)
    {
      float3 V      = dirFromCos(cosv[i], 0.2);
      float3 L      = dirFromCos(-cosv[j], 2.0);  // below the surface
      float3 H      = thinWalledHalfVector(V, L, N);
      float3 mirror = float3(L.x, L.y, -L.z);
      maxThin       = max(maxThin, length(2.0 * dot(V, H) * H - V - mirror));
      if(H.z <= 0.0)
        maxThin = 1e9;
    }
  outBuf[5] = maxThin;
}

// Charlie sheen against the KHR_materials_sheen GLSL; normalization; the sampler. in: sheenRoughness
void testCharlie(float sheenRoughness)
{
  const float alphaG = sheenRoughness * sheenRoughness;

  // normalization of D(h) h.z, and the mean of h.z under the sampler's density
  const int NT = 4096, NP = 8;
  double    dt   = 0.5 * 3.14159265358979323846 / NT;
  double    norm = 0, meanHzQuad = 0;
  for(int i = 0; i < NT; ++i)
  {
    double th = (double(i) + 0.5) * dt;
    float  h  = float(cos(th));
    double w  = double(charlieD(alphaG, h)) * double(h) * sin(th) * dt * 2.0 * 3.14159265358979323846;
    norm += w;
    meanHzQuad += w * double(h);
  }
  const int N      = 128;
  double    meanHz = 0;
  for(int a = 0; a < N; ++a)
    for(int b = 0; b < N; ++b)
      meanHz += double(charlieSampleH(alphaG, float2((a + 0.5) / N, (b + 0.5) / N)).z);
  meanHz /= N * N;

  float       maxD = 0, maxV = 0;
  int         bad    = 0;
  const float mu[10] = { 1.0, 0.9, 0.75, 0.6, 0.5, 0.45, 0.3, 0.15, 0.05, 0.01 };
  for(int i = 0; i < 10; ++i)
  {
    float d = spec_sheen_distribution(sheenRoughness, mu[i]);
    if(d > 0.0)
      maxD = max(maxD, abs(charlieD(alphaG, mu[i]) - d) / d);
    for(int j = 0; j < 10; ++j)
    {
      float v  = spec_sheen_visibility(sheenRoughness, mu[i], mu[j]);
      float vs = charlieVisibility(alphaG, mu[i], mu[j]);
      maxV     = max(maxV, abs(vs - v) / v);
      if(!(vs > 0.0) || !(vs < 1e30))
        ++bad;
    }
  }
  outBuf[0] = float(norm);
  outBuf[1] = maxD;
  outBuf[2] = maxV;
  outBuf[3] = float(abs(meanHz - meanHzQuad));
  outBuf[4] = float(bad);
  outBuf[5] = abs(charlieLambda(0.5 - 1e-4, alphaG) - charlieLambda(0.5 + 1e-4, alphaG)) / charlieLambda(0.5, alphaG);
}

// Lambert sampling: E[cos] = 2/3, E[cos^2] = 1/2 for the density cos/pi.
void testCosine()
{
  const int N  = 256;
  double    m1 = 0, m2 = 0;
  float     maxLen = 0;
  for(int a = 0; a < N; ++a)
    for(int b = 0; b < N; ++b)
    {
      float3 d = sampleCosineHemisphere(float2((a + 0.5) / N, (b + 0.5) / N));
      m1 += double(d.z);
      m2 += double(d.z * d.z);
      maxLen = max(maxLen, abs(length(d) - 1.0));
    }
  outBuf[0] = float(m1 / (N * N));
  outBuf[1] = float(m2 / (N * N));
  outBuf[2] = maxLen;
}

// Volume, dispersion, anisotropy, multiple scattering, retroreflection, frames.
void testSmall()
{
  // KHR_materials_volume: T(x) = c^(x / d)
  float       maxBeer = 0;
  const float cols[4] = { 0.1, 0.5, 0.9, 1.0 };
  const float dist[3] = { 0.5, 2.0, 10.0 };
  const float xs[4]   = { 0.0, 0.3, 1.0, 5.0 };
  for(int i = 0; i < 4; ++i)
    for(int j = 0; j < 3; ++j)
      for(int k = 0; k < 4; ++k)
      {
        float3 T   = volumeTransmittance(volumeAttenuationCoefficient(float3(cols[i]), dist[j]), xs[k]);
        float  ref = pow(cols[i], xs[k] / dist[j]);
        maxBeer    = max(maxBeer, abs(T.x - ref) / ref);
      }
  outBuf[0] = maxBeer;
  // attenuationDistance defaults to +infinity: no attenuation
  float inf = asfloat(0x7f800000u);
  outBuf[1] = abs(volumeTransmittance(volumeAttenuationCoefficient(float3(0.3, 0.6, 0.9), inf), 7.0).x - 1.0);

  // KHR_materials_dispersion: n_F - n_C = (n_d - 1) / V_d with dispersion = 20 / V_d
  float       maxDisp = 0;
  const float iors[3] = { 1.2, 1.5, 2.4 };
  const float disp[3] = { 0.1, 0.33, 1.0 };
  for(int i = 0; i < 3; ++i)
    for(int j = 0; j < 3; ++j)
    {
      float Vd = 20.0 / disp[j];
      maxDisp  = max(maxDisp, abs(2.0 * dispersionHalfSpread(iors[i], disp[j]) - (iors[i] - 1.0) / Vd));
    }
  outBuf[2] = maxDisp;
  // KHR_materials_ior: ior = 0 is an infinite index, dispersion has no effect on it
  outBuf[3] = abs(dispersionHalfSpread(0.0, 1.0));

  // Turquin: the compensated albedo of f0 = 1 is exactly 1, and f0 = 0 is not compensated
  float maxMs1 = 0, maxMs0 = 0;
  for(int k = 1; k <= 20; ++k)
  {
    float E = k / 20.0;
    maxMs1  = max(maxMs1, abs(E * multiScatterFactor(E, float3(1.0), 1e-3).x - 1.0));
    maxMs0  = max(maxMs0, abs(multiScatterFactor(E, float3(0.0), 1e-3).x - 1.0));
  }
  outBuf[4] = maxMs1;
  outBuf[5] = maxMs0;

  // KHR_materials_retroreflection: V_retro = reflect(-V, N)
  float3 N  = normalize(float3(0.2, -0.3, 0.9));
  float3 V  = normalize(float3(0.5, 0.4, 0.6));
  outBuf[6] = length(retroreflectedView(V, N) - reflect(-V, N));

  // Frames: orthonormal and right-handed (T x B = N), and the tangent of the two-argument form lies in the plane
  float maxFrame = 0;
  for(int i = 0; i < 3; ++i)
  {
    float3 n = normalize(i == 0 ? float3(0, 0, -1) : (i == 1 ? float3(0.3, 0.2, 0.93) : float3(-0.7, 0.1, -0.2)));
    Frame  f = makeFrame(n);
    maxFrame = max(maxFrame, abs(dot(f.T, f.B)) + abs(dot(f.T, f.N)) + abs(dot(f.B, f.N)) + abs(length(f.T) - 1.0)
                                 + abs(length(f.B) - 1.0) + length(cross(f.T, f.B) - f.N));
    Frame g  = makeFrame(n, float3(0.3, 0.8, 0.1));
    maxFrame = max(maxFrame, abs(dot(g.T, g.N)) + abs(length(g.T) - 1.0) + length(cross(g.T, g.B) - g.N));
  }
  outBuf[7] = maxFrame;

  // setFrame, the one way a material gets its frame. A mesh tangent far from perpendicular to the normal (T.N about 0.6, as
  // interpolated or non-uniformly scaled tangents give in real scenes) must still end in an orthonormal, right-handed
  // frame, and the coat normal must be a unit vector in it: the shading normal itself when the coat has none of its own,
  // else the coat normal given. A coat normal longer than 1 puts N.H past 1, where D(h) has a pole.
  float maxSetFrame = 0;
  for(int i = 0; i < 3; ++i)
  {
    float3   n  = normalize(i == 0 ? float3(0, 0, 1) : (i == 1 ? float3(0.3, 0.2, 0.93) : float3(-0.7, 0.1, -0.2)));
    float3   t  = normalize(n * 0.6 + float3(0.8, -0.3, 0.2));
    float3   nc = i == 2 ? normalize(n + float3(0.1, 0.3, -0.2)) : n;
    Material m  = {};
    setFrame(m, n, t, nc);
    Frame f   = m.core.frame;
    float err = abs(dot(f.T, f.B)) + abs(dot(f.T, f.N)) + abs(dot(f.B, f.N)) + abs(length(f.T) - 1.0)
                + abs(length(f.B) - 1.0) + length(cross(f.T, f.B) - f.N) + length(f.N - n);
    err += abs(length(m.Nc) - 1.0) + length(f.toWorld(m.Nc) - nc);
    if(i != 2)
      err += length(m.Nc - float3(0, 0, 1));
    maxSetFrame = max(maxSetFrame, err);
  }
  outBuf[8] = maxSetFrame;

  // The GGX distribution at and near the mirror direction, for the smoothest surfaces the renderer makes: a coat of roughness
  // 0.001 (alpha 1e-6, alpha^2 = 1e-12) and a base of alpha 2e-6. Appendix B's printed form, alpha^2 / (pi (N.H^2 (alpha^2 - 1) +
  // 1)^2), is infinite in float at N.H == 1 (alpha^2 - 1 rounds to -1), and the weights built on it are NaN: a next-event sample
  // that lands there poisons a pixel for good. The value must be finite and equal to the exact one (double) at every angle.
  float       maxCoatD  = 0;
  float       nonFinite = 0;
  const float angles[7] = { 0.0, 1e-5, 1e-4, 3e-4, 1e-3, 1e-2, 0.1 };
  for(int i = 0; i < 7; ++i)
  {
    const float  th  = angles[i];
    const float3 h   = float3(sin(th), 0.0, cos(th));
    const float  d   = ggxD(1e-6, h, float3(0, 0, 1));
    const double a2  = double(1e-6f) * double(1e-6f);
    const double s2  = double(h.x) * double(h.x);
    const double c2  = double(h.z) * double(h.z);
    const double ref = a2 / (3.14159265358979323846 * (s2 + c2 * a2) * (s2 + c2 * a2));
    if(!isfinite(d) || d <= 0.0)
      nonFinite += 1.0;
    else
      maxCoatD = max(maxCoatD, float(abs(double(d) - ref) / ref));
  }
  const float dBase = ggxD(float2(2e-6), float3(0, 0, 1));
  if(!isfinite(dBase) || dBase <= 0.0)
    nonFinite += 1.0;
  // The coat lobe of a material at that roughness, with the light exactly in the mirror direction of the view: value, density and the
  // balance weight against a light technique must all be finite
  Material mc     = {};
  mc.clearcoat    = 1.0;
  mc.alphaCoat    = 1e-6;
  const float3 Vc = normalize(float3(0.3, 0.1, 0.9));
  const View   vc = makeView(mc, Vc, noAlbedos());
  float3       cv;
  float        cp;
  coatTerms(mc, vc, vc.V, float3(-vc.V.x, -vc.V.y, vc.V.z), cv, cp);
  const float wl = 1.0 / (1.0 + cp);
  if(!all(isfinite(cv)) || !isfinite(cp) || cp <= 0.0 || !all(isfinite(cv * wl)) || max3(cv) <= 0.0)
    nonFinite += 1.0;
  // A direction the sampler draws from that coat: it must not be absorbed, and its weight is G2/G1, close to 1. The sampler
  // absorbs a sample whose weight is NaN, which silently removed every mirror reflection of a smooth coat (D, the density and
  // the weight were Inf / Inf).
  for(int i = 0; i < 16; ++i)
  {
    const float3       xi = float3((float(i) + 0.5) / 16.0, frac(float(i) * 0.618034), 0.5);
    const SampleResult sr = sampleLobe(mc, vc, xi, kLobeCoat, bsdf::NoAlbedoTable());
    if(sr.event == kEventNone || !all(isfinite(sr.weight)) || sr.weight.x < 0.99 || sr.weight.x > 1.0001)
      nonFinite += 1.0;
  }
  outBuf[9]  = maxCoatD;
  outBuf[10] = nonFinite;
}

// The iridescence Fresnel against the extension's GLSL, and its limits.
void testThinFilm()
{
  const float3 f0s[3]  = { float3(0.04), float3(0.9, 0.6, 0.3), float3(0.95) };
  const float  iors[3] = { 1.3, 1.8, 1.05 };
  const float  thk[5]  = { 0.0, 100.0, 250.0, 400.0, 800.0 };
  const float  cs[5]   = { 1.0, 0.8, 0.5, 0.2, 0.05 };
  float        maxDiff = 0, minV = 1e9, maxV = -1e9;
  int          bad = 0;
  for(int a = 0; a < 3; ++a)
    for(int b = 0; b < 3; ++b)
      for(int c = 0; c < 5; ++c)
        for(int d = 0; d < 5; ++d)
        {
          float3 f = iridescentFresnel(1.0, iors[b], f0s[a], thk[c], cs[d]);
          float3 r = spec_iridescent_fresnel(1.0, iors[b], f0s[a], thk[c], cs[d]);
          maxDiff  = max(maxDiff, max3(abs(f - r)));
          minV     = min(minV, min(f.x, min(f.y, f.z)));
          if(max3(f) > maxV)
          {
            maxV      = max3(f);
            outBuf[5] = float(a);  // where the reflectance is largest: base F0, film index, thickness, cosine
            outBuf[6] = float(b);
            outBuf[7] = float(c);
            outBuf[8] = float(d);
          }
          if(!(f.x == f.x) || !(f.y == f.y) || !(f.z == f.z))
            ++bad;
        }
  outBuf[0] = maxDiff;
  outBuf[1] = minV;
  outBuf[2] = maxV;
  // total internal reflection inside the film: outside 1.5, film 1.0, steep angle
  outBuf[3] = iridescentFresnel(1.5, 1.0, float3(0.04), 300.0, 0.5).x;
  outBuf[4] = float(bad);

  // The extension's guard against a base F0 of 1, baseF0 + 0.0001, rounds to exactly 1.0 for baseF0 = 0.9999 in float32: the index
  // 1 / (1 - 1) is infinite and the film-to-base interface gives inf / inf (NaN, which max() then turns into a black 0). The
  // guard's result for baseF0 = 1 is used there, so the reflectance is that of the neighbouring baseF0 = 1.
  const float3 nearOne = iridescentFresnel(1.0, 1.3, float3(0.9999), 250.0, 0.8);
  const float3 one     = iridescentFresnel(1.0, 1.3, float3(1.0), 250.0, 0.8);
  outBuf[9]            = max3(abs(nearOne - one));
  outBuf[10] = (!(nearOne.x == nearOne.x) || !(nearOne.y == nearOne.y) || !(nearOne.z == nearOne.z)) ? 1.0 : 0.0;
}

// Dispersion by wavelength, the phase function, the extinction coefficient.
void testVolume()
{
  // KHR_materials_dispersion: n_F - n_C = (n_d - 1) / V_d with dispersion = 20 / V_d; n(lambda_d) = n_d (DSP-3).
  // F, d and C are the Fraunhofer lines at 486.13, 587.56 and 656.27 nm.
  float       maxSpread = 0, maxNd = 0;
  const float iors[3] = { 1.2, 1.5, 2.4 };
  const float disp[3] = { 0.1, 0.33, 1.0 };
  for(int i = 0; i < 3; ++i)
    for(int j = 0; j < 3; ++j)
    {
      const float Vd     = 20.0 / disp[j];
      const float spread = dispersedIor(iors[i], disp[j], 486.13) - dispersedIor(iors[i], disp[j], 656.27);
      maxSpread          = max(maxSpread, abs(spread - (iors[i] - 1.0) / Vd) / ((iors[i] - 1.0) / Vd));
      maxNd              = max(maxNd, abs(dispersedIor(iors[i], disp[j], 587.56) - iors[i]));
    }
  outBuf[0] = maxSpread;
  outBuf[1] = maxNd;
  outBuf[2] = abs(dispersedIor(0.0, 1.0, 450.0));        // ior 0 stays 0: dispersion has no effect on it
  outBuf[3] = abs(dispersedIor(1.0, 1.0, 450.0) - 1.0);  // air stays air

  // the RGB of the wavelengths adds up to white over the range (1 nm steps), and a uniformly sampled wavelength with its
  // weight is an unbiased estimator of that sum
  double3 sum = double3(0.0), est = double3(0.0);
  for(int w = 399; w <= 669; ++w)
    sum += double3(wavelengthToRgb(float(w)));
  const int N = 4096;
  for(int k = 0; k < N; ++k)
    est += double3(wavelengthWeight(sampleWavelength((k + 0.5) / N)));
  est /= N;
  outBuf[4] = float(max(abs(sum.x - 1.0), max(abs(sum.y - 1.0), abs(sum.z - 1.0))));
  outBuf[5] = float(max(abs(est.x - 1.0), max(abs(est.y - 1.0), abs(est.z - 1.0))));

  // Henyey-Greenstein: normalized over the sphere, mean cosine g, and the sampler draws that mean
  float       maxNorm = 0, maxMean = 0, maxSamp = 0;
  const float gs[5] = { -0.7, -0.2, 0.0, 0.4, 0.85 };
  for(int i = 0; i < 5; ++i)
  {
    double    norm = 0, mean = 0;
    const int NT = 20000;
    for(int t = 0; t < NT; ++t)
    {
      const double c = -1.0 + (double(t) + 0.5) * 2.0 / NT;
      const double p = double(henyeyGreenstein(float(c), gs[i]));
      norm += p * 2.0 * 3.14159265358979323846 * 2.0 / NT;
      mean += p * c * 2.0 * 3.14159265358979323846 * 2.0 / NT;
    }
    maxNorm              = max(maxNorm, float(abs(norm - 1.0)));
    maxMean              = max(maxMean, float(abs(mean - gs[i])));
    double       sampled = 0;
    const int    M       = 256;
    const float3 wi      = normalize(float3(0.3, -0.5, 0.8));
    for(int a = 0; a < M; ++a)
      for(int b = 0; b < M; ++b)
        sampled += dot(sampleHenyeyGreenstein(float2((a + 0.5) / M, (b + 0.5) / M), gs[i], wi), wi);
    maxSamp = max(maxSamp, float(abs(sampled / (M * M) - gs[i])));
  }
  outBuf[6] = maxNorm;
  outBuf[7] = maxMean;
  outBuf[8] = maxSamp;

  // the extinction coefficient: T(x) = exp(-sigma_t x) = c^(x / d), and a black channel stays finite
  float maxBeer = 0;
  for(int i = 0; i < 3; ++i)
  {
    const float  c = 0.1 + 0.4 * i;
    const float3 T = exp(-extinctionCoefficient(float3(c), 2.5) * 3.0);
    maxBeer        = max(maxBeer, abs(T.x - pow(c, 3.0 / 2.5)) / pow(c, 3.0 / 2.5));
  }
  outBuf[9]  = maxBeer;
  outBuf[10] = extinctionCoefficient(float3(0.0, 1.0, 0.5), 1.0).x < 1e30 ? 0.0 : 1.0;

  // valid parameters are not changed: a dark color (0.0001) and a very small distance (1e-8) give the transmittance c^(x / d)
  const float Tdark = exp(-extinctionCoefficient(float3(0.0001), 1.0).x * 1.0);
  const float Tthin = exp(-extinctionCoefficient(float3(0.5), 1e-8).x * 1e-8);
  outBuf[18]        = max(abs(Tdark - 0.0001) / 0.0001, abs(Tthin - 0.5) / 0.5);

  // The rule that every follower of a path through glass applies (the path tracer, the photon tracer): dispersive volume glass
  // takes a wavelength when the path has none; a path that carries one, thin-walled glass and a material without dispersion
  // do not; the wavelength comes from xi and its weight tints the transmission lobe (DSP-4)
  Material glass     = {};
  glass.dispersion   = 6.0;
  glass.thickness    = 0.05;
  glass.transmission = 1.0;
  Material thin      = glass;
  thin.thickness     = 0.0;
  Material plain     = glass;
  plain.dispersion   = 0.0;
  int wrong          = 0;
  wrong += needsWavelength(glass, 0.0) ? 0 : 1;
  wrong += needsWavelength(glass, 550.0) ? 1 : 0;
  wrong += needsWavelength(thin, 0.0) ? 1 : 0;
  wrong += needsWavelength(plain, 0.0) ? 1 : 0;
  takeWavelength(glass, 0.25);
  const float lambda = lerp(kWavelengthMin, kWavelengthMax, 0.25);
  outBuf[11]         = float(wrong);
  outBuf[12]         = abs(glass.wavelength - lambda) + length(glass.transmissionColor - wavelengthWeight(lambda));

  // The denser side of a volume boundary: total internal reflection follows the indices the transmission lobe refracts with.
  // eta (1.5, 1), V.z 0.735: sin^2 = 2.25 * 0.46 = 1.035 is total internal reflection at the material's index, but at 650 nm
  // with dispersion 6 the index is 1.458 and the refraction passes (0.978), so the Fresnel is Schlick's, below 1.
  Material dense        = {};
  dense.eta             = float2(1.5, 1.0);
  dense.thickness       = 0.05;
  dense.f0              = float3(0.04);
  dense.f90             = 1.0;
  Material dispersive   = dense;
  dispersive.dispersion = 6.0;
  dispersive.wavelength = 650.0;
  outBuf[13]            = dielectricFresnel(dispersive, 0.735, float3(0.0)).x;  // < 1
  outBuf[14]      = dielectricFresnel(dense, 0.735, float3(0.0)).x;  // 1: total internal reflection without dispersion
  Material noWave = dispersive;
  noWave.wavelength = 0.0;  // dispersion with no wavelength on the path: the material's index
  outBuf[15]        = dielectricFresnel(noWave, 0.735, float3(0.0)).x;  // 1

  // The sampler keeps a share for the dielectric specular whenever it can reflect: f0 = 0, f90 = 1 at V = N has F(N.V) = 0, yet
  // the Schlick term is positive at other half vectors. With f0 = f90 = 0 the reflection is off and the share is 0.
  Material spec = {};
  setFrame(spec, float3(0, 0, 1), float3(1, 0, 0), float3(0, 0, 1));
  spec.core.metallic = 0.0;  // the defaults of Material are a metal with f0 = 0.04
  spec.f0            = float3(0.0);
  spec.f90           = 1.0;
  const float3 Vn    = float3(0, 0, 1);
  outBuf[16]         = makeView(spec, Vn, noAlbedos()).selGgx;  // > 0
  spec.f90           = 0.0;
  outBuf[17]         = makeView(spec, Vn, noAlbedos()).selGgx;  // 0
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
  const int test = int(inBuf[0]);
  if(test == TEST_GGX)
    testGgx(inBuf[1], inBuf[2], inBuf[3]);
  else if(test == TEST_G2)
    testG2(inBuf[1]);
  else if(test == TEST_ANISO)
    testAniso(inBuf[1], inBuf[2], inBuf[3], inBuf[4]);
  else if(test == TEST_FRESNEL)
    testFresnel();
  else if(test == TEST_REFRACT)
    testRefract();
  else if(test == TEST_CHARLIE)
    testCharlie(inBuf[1]);
  else if(test == TEST_COSINE)
    testCosine();
  else if(test == TEST_SMALL)
    testSmall();
  else if(test == TEST_THINFILM)
    testThinFilm();
  else if(test == TEST_VOLUME)
    testVolume();
}

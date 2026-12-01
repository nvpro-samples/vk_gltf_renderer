/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The GGX table that nvpro_core2 bakes (nvshaders/hdr_integrate_brdf.slang, A + B) against the exact albedo of the
// specification's specular BRDF, by quadrature over the hemisphere. The multiple scattering of shaders/bsdf divides by this
// albedo, so the table has to be the albedo of the BRDF the lobes evaluate: with the height-correlated Smith masking.
// Compiled to C++ by slangc and run on the CPU: see run_tests.py.

#include "hdr_integrate_brdf.slang"  // integrateBrdf: the table the renderer bakes for the GGX albedo

RWStructuredBuffer<float> inBuf;
RWStructuredBuffer<float> outBuf;

// D_GGX and V_GGX as the specification prints them (Appendix B): height-correlated visibility, V = G / (4 N.L N.V)
float specD(float nh, float alpha)
{
  const float a2 = alpha * alpha;
  const float d  = nh * nh * (a2 - 1.0) + 1.0;
  return a2 / (3.14159265358979 * d * d);
}
float specV(float nl, float nv, float alpha)
{
  const float a2 = alpha * alpha;
  return 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2));
}

// E(V): the albedo of the single-scattering GGX BRDF with F = 1, by quadrature, independent of the table.
float ggxAlbedoExact(float nv, float alpha, int NZ, int NP)
{
  const float3 V   = float3(sqrt(max(0.0, 1.0 - nv * nv)), 0.0, nv);
  double       sum = 0;
  for(int i = 0; i < NZ; ++i)
    for(int j = 0; j < NP; ++j)
    {
      const float  z = (float(i) + 0.5) / float(NZ), p = 2.0 * 3.14159265358979 * (float(j) + 0.5) / float(NP);
      const float  s = sqrt(1.0 - z * z);
      const float3 L = float3(s * cos(p), s * sin(p), z);
      const float3 H = normalize(V + L);
      if(H.z > 0.0)
        sum += double(specD(H.z, alpha) * specV(z, nv, alpha) * z);  // specular_brdf * cos
    }
  return float(sum * 2.0 * 3.14159265358979 / double(NZ * NP));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
  const float  perceptualRoughness = inBuf[0];
  const float  nv                  = inBuf[1];
  const float2 ab                  = integrateBrdf(nv, perceptualRoughness);
  outBuf[0]                        = ab.x + ab.y;
  outBuf[1]                        = ggxAlbedoExact(nv, perceptualRoughness * perceptualRoughness, 800, 1600);
}

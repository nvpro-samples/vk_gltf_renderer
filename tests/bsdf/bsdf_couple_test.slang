/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The coupling of the diffuse to the specular (Kulla and Conty 2017, bsdf::diffuseLeft) against what it is meant to be:
//   - reciprocal: f(V, L) = f(L, V);
//   - the albedo of the diffuse reflection over L is exactly 1 - E(V), E the albedo of the specular with its Fresnel, so the
//     diffuse and the specular never reflect more than arrives (a furnace is flat); the specification's fresnel_mix, which the BSDF
//     keeps where there is no table, is not;
//   - ggxAverageS and ggxAverageW, the fits the coupling uses for the average of E, against the average of the table.
// The table here is exact, by quadrature over the half vectors, independent of the baked table (that is the `table` suite's).
// Compiled to C++ by slangc and run on the CPU: see run_tests.py. The runner is couple_runner.cpp.

#include "bsdf/bsdf_sample.h.slang"
#include "exact_table.h.slang"

RWStructuredBuffer<float> inBuf;
RWStructuredBuffer<float> outBuf;

static const float kPi = 3.14159265358979323846;

float3 hemisphereDir(float z, float v)  // z the cosine with the normal, v the azimuth in turns
{
  const float s = sqrt(max(0.0, 1.0 - z * z));
  const float p = 2.0 * kPi * v;
  return float3(s * cos(p), s * sin(p), z);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
  const float roughness = inBuf[0];
  const float mu        = inBuf[1];
  const int   what      = int(inBuf[2]);  // 0: the view's checks, 1: the fits of the roughness, 2: a volume boundary, 3: the diffuse color
  const float f0        = inBuf[3];       // the dielectric's F0 (what: 0)

  const ExactTable tab = makeExactTable(roughness);

  if(what == 1)
  {
    // the average over the view, 2 integral of mu E(mu) dmu, of the table (trapezoid), against the fits
    double aS = 0, aW = 0;
    for(int i = 0; i < kExactNodes - 1; ++i)
    {
      const float m0 = float(i) / float(kExactNodes - 1), m1 = float(i + 1) / float(kExactNodes - 1);
      aS += double(0.5 * (m0 * tab.S[i] + m1 * tab.S[i + 1]) * (m1 - m0));
      aW += double(0.5 * (m0 * tab.W[i] + m1 * tab.W[i + 1]) * (m1 - m0));
    }
    outBuf[0] = float(2.0 * aS);
    outBuf[1] = bsdf::ggxAverageS(roughness);
    outBuf[2] = float(2.0 * aW);
    outBuf[3] = bsdf::ggxAverageW(roughness);
    return;
  }

  if(what == 2)
  {
    // A volume boundary. Its denser side has a Fresnel the table's Schlick does not know (the angle on the less dense side, and total
    // internal reflection: dielectricFresnel), so the diffuse keeps fresnel_mix there, with or without the table; its air side is
    // coupled. out: [0, 1] the diffuse integral on the denser side, with the table | without, [2, 3] on the air side.
    const float3        Vv = float3(sqrt(1.0 - mu * mu), 0.0, mu);
    bsdf::NoAlbedoTable noTable;
    for(int side = 0; side < 2; ++side)
    {
      bsdf::Material m = bsdf::makeMaterial(float3(1.0), 0.0, roughness, float3(0, 0, 1));
      m.thickness      = 1.0;
      m.eta            = side == 0 ? float2(1.5, 1.0) : float2(1.0, 1.5);
      const float2  sw = tab.ggx(mu, roughness);
      bsdf::Albedos al = bsdf::noAlbedos();
      al.ggx           = sw.x;
      al.ggxW          = sw.y;
      const bsdf::View vv = bsdf::makeView(m, Vv, al);
      double           withTable = 0, without = 0;
      for(int i = 0; i < 64; ++i)
        for(int j = 0; j < 32; ++j)
        {
          const float3 L  = hemisphereDir((float(i) + 0.5) / 64.0, (float(j) + 0.5) / 32.0);
          const float  dw = 2.0 * kPi / float(64 * 32);
          float        p;
          withTable += double(bsdf::lobeValue(m, vv, bsdf::kLobeDiffuse, Vv, L, tab, p).x * dw);
          without += double(bsdf::lobeValue(m, vv, bsdf::kLobeDiffuse, Vv, L, noTable, p).x * dw);
        }
      outBuf[2 * side + 0] = float(withTable);
      outBuf[2 * side + 1] = float(without);
    }
    return;
  }

  if(what == 3)
  {
    // The diffuse reflection has a color of its own (the thin-walled scatter blends it): the metal does not read it, the dielectric's
    // diffuse is proportional to it. out: [0, 1] a metal with the diffuse color 0.1 | with the base color, [2, 3] the diffuse integral of
    // a dielectric with 0.1 | with the base color 0.8
    const float3 Vv = float3(sqrt(1.0 - mu * mu), 0.0, mu);
    for(int kind = 0; kind < 2; ++kind)
    {
      float vals[2];
      for(int variant = 0; variant < 2; ++variant)
      {
        bsdf::Material m = bsdf::makeMaterial(float3(0.8), kind == 0 ? 1.0 : 0.0, roughness, float3(0, 0, 1));
        m.diffuseColor   = variant == 0 ? float3(0.1) : float3(0.8);
        const float2  sw = tab.ggx(mu, roughness);
        bsdf::Albedos al = bsdf::noAlbedos();
        al.ggx           = sw.x;
        al.ggxW          = sw.y;
        const bsdf::View vv = bsdf::makeView(m, Vv, al);
        double           sum = 0;
        for(int i = 0; i < 64; ++i)
          for(int j = 0; j < 32; ++j)
          {
            const float3 L = hemisphereDir((float(i) + 0.5) / 64.0, (float(j) + 0.5) / 32.0);
            float        p;
            const float  v = kind == 0 ? bsdf::evaluateReflection(m, vv, L, tab).x : bsdf::lobeValue(m, vv, bsdf::kLobeDiffuse, Vv, L, tab, p).x;
            sum += double(v * (2.0 * kPi / float(64 * 32)));
          }
        vals[variant] = float(sum);
      }
      outBuf[2 * kind + 0] = vals[0];
      outBuf[2 * kind + 1] = vals[1];
    }
    return;
  }

  // a white dielectric of the given F0, nothing else
  const float3         N = float3(0, 0, 1);
  bsdf::Material m = bsdf::makeMaterial(float3(1.0), 0.0, roughness, N);
  m.f0             = float3(f0);
  const float3         V = float3(sqrt(1.0 - mu * mu), 0.0, mu);

  // the albedos of the view: what the renderer's lookup gives (S), so the multiple scattering is in
  const float2     svw = tab.ggx(mu, roughness);
  bsdf::Albedos    alb = bsdf::noAlbedos();
  alb.ggx              = svw.x;
  alb.ggxW             = svw.y;
  const bsdf::View v   = bsdf::makeView(m, V, alb);
  bsdf::NoAlbedoTable none;

  // the integral over L of the diffuse lobe, coupled and with fresnel_mix (a grid resolves it; the specular is a spike at low
  // roughness that a grid does not, and its albedo is known: E with the multiple scattering)
  const int NZ = 128, NP = 64;
  double    diffuse = 0, diffuseMix = 0;
  for(int i = 0; i < NZ; ++i)
    for(int j = 0; j < NP; ++j)
    {
      const float3 L  = hemisphereDir((float(i) + 0.5) / float(NZ), (float(j) + 0.5) / float(NP));
      const float  dw = 2.0 * kPi / float(NZ * NP);
      float        p;
      diffuse += double(bsdf::lobeValue(m, v, bsdf::kLobeDiffuse, V, L, tab, p).x * dw);
      diffuseMix += double(bsdf::lobeValue(m, v, bsdf::kLobeDiffuse, V, L, none, p).x * dw);
    }
  const float ms = 1.0 + m.f0.x * (1.0 / max(svw.x, 1e-3) - 1.0);        // the specular's multiple scattering, as ggxValue applies it
  const float E  = (m.f0.x * (svw.x - svw.y) + m.f90 * svw.y) * ms;       // its albedo, Fresnel and multiple scattering in

  // Reciprocity of the diffuse lobe: f(V, L) = f(L, V), with f = value / cos. Both views carry the table's albedos, which is what
  // switches the coupling on (without them the view's half is unset and the lobe is fresnel_mix, which is reciprocal on its own, so
  // the check would pass without testing the coupling); `apart` is how far the coupled lobe is from fresnel_mix at these pairs, to
  // prove the check looks at the coupling.
  float recip = 0.0, apart = 0.0;
  for(int k = 0; k < 8; ++k)
  {
    const float3 A = hemisphereDir(0.15 + 0.1 * float(k), 0.13 * float(k) + 0.05);
    const float3 B = hemisphereDir(0.9 - 0.09 * float(k), 0.31 * float(k) + 0.2);
    float        p;
    const float2  swA = tab.ggx(A.z, roughness), swB = tab.ggx(B.z, roughness);
    bsdf::Albedos alA = bsdf::noAlbedos(), alB = bsdf::noAlbedos();
    alA.ggx           = swA.x;
    alA.ggxW          = swA.y;
    alB.ggx           = swB.x;
    alB.ggxW          = swB.y;
    const bsdf::View va  = bsdf::makeView(m, A, alA);
    const bsdf::View vb  = bsdf::makeView(m, B, alB);
    const float      fAB = bsdf::lobeValue(m, va, bsdf::kLobeDiffuse, A, B, tab, p).x / B.z;
    const float      fBA = bsdf::lobeValue(m, vb, bsdf::kLobeDiffuse, B, A, tab, p).x / A.z;
    const float      fMix = bsdf::lobeValue(m, va, bsdf::kLobeDiffuse, A, B, none, p).x / B.z;
    recip                = max(recip, abs(fAB - fBA) / max(fAB, 1e-6));
    apart                = max(apart, abs(fAB - fMix) / max(fMix, 1e-6));
  }

  outBuf[0] = float(diffuse);
  outBuf[1] = 1.0 - E;
  outBuf[2] = float(diffuse) + E;
  outBuf[3] = float(diffuseMix) + E;
  outBuf[4] = recip;
  outBuf[5] = apart;
}

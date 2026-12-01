/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "bsdf/bsdf.h.slang"

// exact_table: the GGX table of the renderer (bsdf::IAlbedoTable) by quadrature, for the CPU tests: independent of the baked table
// (that one is the `table` suite's), so a test that reads it checks the BSDF and not the bake.

static const int   kExactNodes = 129;  // nodes over the cosine, 0 to 1
static const float kExactPi    = 3.14159265358979323846;

// (S, W) of the GGX lobe at the cosine mu and the perceptual roughness r, by quadrature over the visible half vectors: the albedo
// with a Fresnel of 1, and its part that Schlick's (1 - V.H)^5 carries.
float2 exactSW(float mu, float r)
{
  const float  a2 = bsdf::sq(bsdf::sq(r));
  const int    NU = 96, NP = 48;
  const float3 V  = float3(sqrt(max(0.0, 1.0 - mu * mu)), 0.0, mu);
  double       s = 0, w = 0;
  for(int i = 0; i < NU; ++i)
  {
    const float u  = (float(i) + 0.5) / float(NU);  // the half vector's polar angle, distributed as D cos(theta_h)
    const float ch = 1.0 / sqrt(1.0 + a2 * u / (1.0 - u));
    const float sh = sqrt(1.0 - ch * ch);
    for(int j = 0; j < NP; ++j)
    {
      const float  p  = 2.0 * kExactPi * (float(j) + 0.5) / float(NP);
      const float3 H  = float3(sh * cos(p), sh * sin(p), ch);
      const float  VH = dot(V, H);
      if(VH <= 0.0)
        continue;
      const float3 L = 2.0 * VH * H - V;
      if(L.z <= 0.0)
        continue;
      const float vis = 0.5 / (L.z * sqrt(a2 + (1.0 - a2) * mu * mu) + mu * sqrt(a2 + (1.0 - a2) * L.z * L.z));
      const float g   = vis * L.z * 4.0 * VH / ch;
      s += double(g);
      w += double(g * pow(1.0 - VH, 5.0));
    }
  }
  return float2(float(s / double(NU * NP)), float(w / double(NU * NP)));
}

// The exact table for one roughness, read by linear interpolation over the cosine
struct ExactTable : bsdf::IAlbedoTable
{
  float S[kExactNodes];
  float W[kExactNodes];
  float2 ggx(float cosine, float perceptualRoughness)
  {
    const float x = clamp(cosine, 0.0, 1.0) * float(kExactNodes - 1);
    const int   i = min(int(x), kExactNodes - 2);
    const float f = x - float(i);
    return float2(lerp(S[i], S[i + 1], f), lerp(W[i], W[i + 1], f));
  }
}

ExactTable makeExactTable(float perceptualRoughness)
{
  ExactTable t;
  for(int i = 0; i < kExactNodes; ++i)
  {
    const float2 sw = exactSW(max(float(i) / float(kExactNodes - 1), 1e-3), perceptualRoughness);
    t.S[i]          = sw.x;
    t.W[i]          = sw.y;
  }
  return t;
}

// The perceptual roughness a material's table is read at (the isotropic average of its alphas, as lookupAlbedos does)
float tableRoughness(bsdf::Material m)
{
  return sqrt(0.5 * (m.core.alpha.x + m.core.alpha.y));
}

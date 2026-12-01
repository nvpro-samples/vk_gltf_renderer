/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The whole BSDF against the whole specification: spec_oracle.h.slang (every clause of CONFORMANCE.md that has a closed
// form) against the BSDF of shaders/bsdf, for random (V, L) pairs. Compiled to C++ by slangc and run on the CPU: see
// run_tests.py. The runner is compose_runner.cpp.

#include "bsdf/bsdf_sample.h.slang"
#include "presets.h.slang"


RWStructuredBuffer<float> inBuf;
RWStructuredBuffer<float> outBuf;

// ------------------------------------------------------------------------------------------------
// The implementation under test, behind one function: the cosine-weighted BSDF
// ------------------------------------------------------------------------------------------------
float3 implementation(spec::Material s, float3 V, float3 L)
{
  bsdf::Material m = prepare(s);
  return bsdf::evaluate(m, bsdf::makeView(m, V, albedosOf(s)), L, bsdf::NoAlbedoTable());
}

float3 sphereDir(float u, float v)  // uniform on the sphere
{
  const float z = 1.0 - 2.0 * u;
  const float s = sqrt(max(0.0, 1.0 - z * z));
  const float p = 2.0 * spec::PI * v;
  return float3(s * cos(p), s * sin(p), z);
}

// in: preset, number of pairs. out: max |difference| / (1e-3 + |specification|) over pairs and channels, the largest
// value of the specification, the number of pairs where one side is zero and the other is not.
void testPointwise(int id, int pairs)
{
  uint  seed   = 12345u + uint(id) * 7919u;
  float maxErr = 0.0, maxRef = 0.0;
  int   zeroMismatch = 0;
  for(int i = 0; i < pairs + 200; ++i)
  {
    // the view in the upper hemisphere, the light anywhere; then 200 pairs with the view at the horizon and the light at
    // its mirror image about the normal, where V.H is small and only a Fresnel term that rises at grazing angles shows
    const bool   grazing = i >= pairs;
    const float  vz      = grazing ? 0.02 + 0.1 * rnd(seed) : 0.03 + 0.97 * rnd(seed);
    const float  vp      = 2.0 * spec::PI * rnd(seed);
    const float3 V       = float3(sqrt(1.0 - vz * vz) * cos(vp), sqrt(1.0 - vz * vz) * sin(vp), vz);
    const float3 L = grazing ? normalize(float3(-V.x + 0.05 * (rnd(seed) - 0.5), -V.y + 0.05 * (rnd(seed) - 0.5), V.z)) :
                               sphereDir(rnd(seed), rnd(seed));

    spec::Material s = preset(id);
    setAlbedos(s, V);
    const float3 ref = spec::evaluate(s, V, L);
    const float3 got = implementation(s, V, L);
    for(int c = 0; c < 3; ++c)
    {
      maxErr = max(maxErr, abs(got[c] - ref[c]) / (1e-3 + abs(ref[c])));
      maxRef = max(maxRef, abs(ref[c]));
    }
    if((max(ref.x, max(ref.y, ref.z)) <= 0.0) != (max(got.x, max(got.y, got.z)) <= 0.0))
      ++zeroMismatch;
  }
  outBuf[0] = maxErr;
  outBuf[1] = maxRef;
  outBuf[2] = float(zeroMismatch);
}

// The core material (bsdf_core.h.slang) against the full BSDF with every extension off: `Material m = {}` with the core fields set,
// the multiple scattering off (noAlbedos), which the core does not have. The value and the density of the lobes, and the sample
// for the same random numbers, must agree: the core is the same BSDF, written small.
// in: pairs. out: [0] max |value difference| / (1e-3 + |full|), [1] max relative difference of the sampled weight, [2] of the
// density, [3] the number of samples where the directions or the events differ, [4] the number of absorbed samples (information),
// [5] max relative difference of the light side of the MIS (evaluateMisCore against evaluateMis: the value and the mixture density).
void testCore(int pairs)
{
  const float metallics[3]  = { 0.0, 0.5, 1.0 };
  const float roughness[4]  = { 0.03, 0.2, 0.6, 1.0 };
  const float anisotropy[2] = { 0.0, 0.7 };
  uint        seed          = 987654u;
  float       maxValue = 0.0, maxWeight = 0.0, maxPdf = 0.0, maxMis = 0.0;
  int         different = 0, absorbedCount = 0;
  for(int mi = 0; mi < 3; ++mi)
    for(int ri = 0; ri < 4; ++ri)
      for(int ai = 0; ai < 2; ++ai)
      {
        bsdf::Material m = {};
        m.core.metallic  = metallics[mi];
        m.core.alpha     = bsdf::anisotropicAlpha(roughness[ri] * roughness[ri], anisotropy[ai]);
        m.core.baseColor = float3(0.9, 0.5, 0.2) * (0.4 + 0.6 * rnd(seed));
        m.diffuseColor   = m.core.baseColor;
        // a tilted frame, so the frame is part of the comparison
        bsdf::setFrame(m, normalize(float3(0.3, -0.2, 0.9)), float3(1, 0, 0), float3(0, 0, 1));
        for(int i = 0; i < pairs; ++i)
        {
          // views from the horizon to the pole, some below the shading horizon (the core bends them up like the full BSDF)
          const float  vz = -0.2 + 1.2 * rnd(seed);
          const float  vp = 2.0 * spec::PI * rnd(seed);
          const float3 V = float3(sqrt(max(0.0, 1.0 - vz * vz)) * cos(vp), sqrt(max(0.0, 1.0 - vz * vz)) * sin(vp), vz);
          const float3 Vw = m.core.frame.toWorld(V);
          const float3 Lw = m.core.frame.toWorld(sphereDir(rnd(seed), rnd(seed)));

          const bsdf::View v    = bsdf::makeView(m, Vw, bsdf::noAlbedos());
          const float3     full = bsdf::evaluate(m, v, Lw, bsdf::NoAlbedoTable());
          const float3     core = bsdf::evaluateCore(m.core, Vw, Lw);
          for(int c = 0; c < 3; ++c)
            maxValue = max(maxValue, abs(core[c] - full[c]) / (1e-3 + abs(full[c])));

          // the light side of the MIS, for a delta light and for an area light
          const float           lightPdf = rnd(seed) < 0.2 ? bsdf::kDirac : 0.05 + 2.0 * rnd(seed);
          const bsdf::MisResult misFull  = bsdf::evaluateMis(m, v, Lw, lightPdf, bsdf::NoAlbedoTable());
          const bsdf::MisResult misCore  = bsdf::evaluateMisCore(m.core, Vw, Lw, lightPdf);
          maxMis = max(maxMis, max(bsdf::max3(abs(misFull.value - misCore.value)) / (1e-3 + bsdf::max3(abs(misFull.value))),
                                   abs(misFull.pdf - misCore.pdf) / (1e-6 + abs(misFull.pdf))));

          const float3             xi = float3(rnd(seed), rnd(seed), rnd(seed));
          const bsdf::SampleResult a  = bsdf::sample(m, v, xi, bsdf::NoAlbedoTable());
          const bsdf::SampleResult b  = bsdf::sampleCore(m.core, Vw, xi);
          if(a.event == bsdf::kEventNone)
            ++absorbedCount;
          if(a.event != b.event || (a.event != bsdf::kEventNone && length(a.L - b.L) > 1e-4))
            ++different;
          else if(a.event != bsdf::kEventNone)
          {
            maxWeight = max(maxWeight, bsdf::max3(abs(a.weight - b.weight)) / (1e-3 + bsdf::max3(abs(a.weight))));
            maxPdf    = max(maxPdf, abs(a.pdf - b.pdf) / (1e-6 + abs(a.pdf)));
          }
        }
      }
  outBuf[0] = maxValue;
  outBuf[1] = maxWeight;
  outBuf[2] = maxPdf;
  outBuf[3] = float(different);
  outBuf[4] = float(absorbedCount);
  outBuf[5] = maxMis;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
  if(int(inBuf[0]) < 0)
    testCore(int(inBuf[1]));
  else
    testPointwise(int(inBuf[0]), int(inBuf[1]));
}

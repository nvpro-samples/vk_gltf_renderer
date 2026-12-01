/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The sampler of shaders/bsdf/bsdf_sample.h.slang against its own evaluation, which bsdf_compose_test.slang ties to the
// specification. Compiled to C++ by slangc and run on the CPU: see run_tests.py.
//
//   KIND_LOBE    one lobe at a time: the density the sampler draws from is the density the evaluation reports (a
//                 16 x 16 histogram of the directions against the quadrature of the pdf over each cell, and the integral
//                 of the pdf against the share of samples that are not absorbed), and the weighted samples add up to
//                 the integral of the lobe's value.
//   KIND_MIX      the whole sampler: the mean weight is the integral of `evaluate`; the light-side weights of
//                 `evaluateMis` plus the BSDF-side weights of the samples add up to the same integral (the balance
//                 heuristic partitions unity, retroreflection branches included); a delta light weights 1.
//   KIND_FURNACE  a white metal with the multiple-scattering compensation and the exact albedo reflects all the light.

#define BSDF_NEW 1
#include "presets.h.slang"
#include "bsdf/bsdf_sample.h.slang"
#include "bsdf/bsdf_ambient.h.slang"
#include "exact_table.h.slang"

RWStructuredBuffer<float> inBuf;
RWStructuredBuffer<float> outBuf;

#define KIND_LOBE 0
#define KIND_MIX 1
#define KIND_FURNACE 2
#define KIND_GLASS 3
#define KIND_AMBIENT 4
#define KIND_DIRECTIONS 5
#define KIND_MIRROR 6

static const float kViewZ[4] = { 0.95, 0.5, 0.15, 0.15 };  // the fourth looks from the side a tilted coat faces away from
static const int NS = 200000;                              // samples per check
#ifndef SAMPLE_NT
#define SAMPLE_NT 1800
#define SAMPLE_NP 288
#endif
static const int NT = SAMPLE_NT;  // quadrature over the sphere: theta cells
static const int NP = SAMPLE_NP;  // and phi cells
static const int NB = 16;         // histogram cells per axis

struct Setup
{
  spec::Material s;
  bsdf::Material m;
  bsdf::View     v;
};

Setup makeSetup(spec::Material s, int viewIdx)
{
  const float  z  = kViewZ[viewIdx];
  const float  az = viewIdx == 3 ? 0.4 + spec::PI : 0.4;  // the tilted coat normal leans towards azimuth 0.2
  const float3 V  = float3(sqrt(1.0 - z * z) * cos(az), sqrt(1.0 - z * z) * sin(az), z);
  setAlbedos(s, V);
  Setup S;
  S.s = s;
  S.m = prepare(s);
  S.v = bsdf::makeView(S.m, V, albedosOf(s));
  return S;
}

// The same view with the exact table's albedo of the base specular (and its Schlick part), which the diffuse's coupling to the specular reads
Setup withExactAlbedos(Setup S, ExactTable tab)
{
  bsdf::Albedos a  = S.v.albedo;
  const float2  sw = tab.ggx(abs(S.v.V.z), tableRoughness(S.m));
  a.ggx            = sw.x;
  a.ggxW           = sw.y;
  S.v              = bsdf::makeView(S.m, S.m.core.frame.toWorld(S.v.V), a);
  return S;
}

int cellOf(float3 L)  // equal-area cells of the sphere, in the material's local frame
{
  const int bz = clamp(int((L.z * 0.5 + 0.5) * NB), 0, NB - 1);
  float     p  = atan2(L.y, L.x);
  if(p < 0.0)
    p += 2.0 * spec::PI;
  const int bp = clamp(int(p / (2.0 * spec::PI) * NB), 0, NB - 1);
  return bz * NB + bp;
}

// Quadrature over the sphere with nt x np cells: the direction of a cell and its solid angle, sin(theta) dtheta dphi
float3 localDir(int i, int j, int nt, int np)
{
  const double th = (double(i) + 0.5) * 3.14159265358979323846 / nt;
  const double ph = (double(j) + 0.5) * 2.0 * 3.14159265358979323846 / np;
  return float3(float(sin(th) * cos(ph)), float(sin(th) * sin(ph)), float(cos(th)));
}
double cellWeight(int i, int nt, int np)
{
  const double th = (double(i) + 0.5) * 3.14159265358979323846 / nt;
  return sin(th) * (3.14159265358979323846 / nt) * (2.0 * 3.14159265358979323846 / np);
}
float3 localDir(int i, int j)
{
  return localDir(i, j, NT, NP);
}
double cellWeight(int i)
{
  return cellWeight(i, NT, NP);
}

// in: preset, view, lobe. out: [0] integral of the pdf, [1] share of samples not absorbed, [2] the largest deviation of
// the histogram in standard deviations, [3..5] integral of the value, [6..8] mean weight times the selection
// probability, [9] the selection probability.
void testLobe(int presetId, int viewIdx, int g)
{
  const ExactTable tab = makeExactTable(tableRoughness(makeSetup(preset(presetId), viewIdx).m));
  Setup       S   = withExactAlbedos(makeSetup(preset(presetId), viewIdx), tab);
  const float sel = bsdf::lobeSelection(S.v, g);
  outBuf[9]       = sel;
  if(!(sel > 0.0))
    return;

  double binQ[NB * NB];
  double binN[NB * NB];
  for(int k = 0; k < NB * NB; ++k)
  {
    binQ[k] = 0.0;
    binN[k] = 0.0;
  }
  // A lobe narrower than the cells is not resolved (a refracted or grazing lobe is narrower still): the sharp lobes get four times the cells per axis
  const float alphaLobe = g == bsdf::kLobeCoat                          ? S.m.alphaCoat :
                          (g == bsdf::kLobeGgx || g == bsdf::kLobeBtdf) ? min(S.m.core.alpha.x, S.m.core.alpha.y) :
                                                                          1.0;
  int         scale     = alphaLobe < 0.13 ? 4 : 1;
  // A near-mirror lobe is a few cells wide even then: integrate a disk of 0.8 rad around its mirror direction instead, with
  // cells of 0.25 mrad. What lies beyond carries about (alpha / 0.8)^2 of the mass.
  const bool patch  = alphaLobe < 0.03 && (g == bsdf::kLobeCoat || g == bsdf::kLobeGgx);
  float3     mirror = float3(-S.v.V.x, -S.v.V.y, S.v.V.z);
  if(g == bsdf::kLobeCoat)
  {
    const float nc = dot(S.m.Nc, S.v.V);
    mirror         = 2.0 * abs(nc) * S.m.Nc - (nc > 0.0 ? S.v.V : S.v.V - 2.0 * nc * S.m.Nc);
  }
  const bsdf::Frame fm = bsdf::makeFrame(mirror);
  const int         nt = patch ? 3200 : NT * scale, np = patch ? 256 : NP * scale;
  double            intPdf = 0.0;
  double3           intVal = double3(0.0);
  for(int i = 0; i < nt; ++i)
  {
    // the weight of a cell: sin(theta) dtheta dphi, over the whole sphere or over the disk of the patch
    const double th = (double(i) + 0.5) * (patch ? 0.8 : 3.14159265358979323846) / nt;
    const double w  = sin(th) * ((patch ? 0.8 : 3.14159265358979323846) / nt) * (2.0 * 3.14159265358979323846 / np);
    for(int j = 0; j < np; ++j)
    {
      float3 L = localDir(i, j, nt, np);
      if(patch)
      {
        const double ph = (double(j) + 0.5) * 2.0 * 3.14159265358979323846 / np;
        L               = fm.toWorld(float3(float(sin(th) * cos(ph)), float(sin(th) * sin(ph)), float(cos(th))));
      }
      float        p;
      const float3 c = bsdf::lobeValue(S.m, S.v, g, S.v.V, L, tab, p);
      intPdf += double(p) * w;
      intVal += double3(c) * w;
      binQ[cellOf(L)] += double(p) * w;
    }
  }

  uint    seed  = 7u + uint(presetId) * 131u + uint(g) * 17u + uint(viewIdx);
  int     valid = 0;
  double3 acc   = double3(0.0);
  float   maxW  = 0.0;
  for(int k = 0; k < NS; ++k)
  {
    const float3             xi = float3(rnd(seed), rnd(seed), rnd(seed));
    const bsdf::SampleResult r  = bsdf::sampleLobe(S.m, S.v, xi, g, tab);
    if(r.event == bsdf::kEventNone)
      continue;
    ++valid;
    maxW = max(maxW, max(r.weight.x, max(r.weight.y, r.weight.z)));
    acc += double3(r.weight);
    binN[cellOf(S.m.core.frame.toLocal(r.L))] += 1.0;
  }

  double zMax = 0.0;
  for(int k = 0; k < NB * NB; ++k)
  {
    const double emp = binN[k] / NS;
    const double q   = binQ[k];
    zMax = max(zMax, abs(emp - q) / sqrt(max(q, 2.0e-5) / NS));  // a cell expecting fewer than 4 samples is not tested tighter
  }
  outBuf[0]  = float(intPdf);
  outBuf[1]  = float(double(valid) / NS);
  outBuf[2]  = float(zMax);
  outBuf[3]  = float(intVal.x);
  outBuf[4]  = float(intVal.y);
  outBuf[5]  = float(intVal.z);
  outBuf[6]  = float(acc.x / NS * sel);
  outBuf[7]  = float(acc.y / NS * sel);
  outBuf[8]  = float(acc.z / NS * sel);
  outBuf[10] = maxW;  // the largest weight a sample of the lobe carries
}

// in: preset, view. out: [0..2] integral of evaluate, [3..5] mean weight of sample(), [6..8] integral of the light-side
// weighted value plus the mean of the BSDF-side weighted samples, [9] integral of the mixture pdf, [10] share of
// samples not absorbed, [11] the largest difference between evaluateMis with a delta light and evaluate, [12] the
// smallest selection probability, [13] the largest deviation, in standard deviations, of a 16 x 16 histogram of the
// sampler's directions from the quadrature of the mixture pdf (only for a retroreflective material: the integrals above
// are the same for a view and its reflection, so only the directions tell the branches apart).
void testMix(int presetId, int viewIdx)
{
  const ExactTable tab = makeExactTable(tableRoughness(makeSetup(preset(presetId), viewIdx).m));
  Setup S = withExactAlbedos(makeSetup(preset(presetId), viewIdx), tab);

  const float pl = 1.0 / (4.0 * spec::PI);  // a light sampled uniformly over the sphere
  double3     E0 = double3(0.0), E1 = double3(0.0);
  double      P = 0.0;
  for(int i = 0; i < NT; ++i)
  {
    const double w = cellWeight(i);
    for(int j = 0; j < NP; ++j)
    {
      const float3 Lw = S.m.core.frame.toWorld(localDir(i, j));
      E0 += double3(bsdf::evaluate(S.m, S.v, Lw, tab)) * w;
      const bsdf::MisResult r = bsdf::evaluateMis(S.m, S.v, Lw, pl, tab);
      E1 += double3(r.value) * w;
      P += double(r.pdf) * w;
    }
  }

  uint    seed  = 99u + uint(presetId) * 131u + uint(viewIdx);
  int     valid = 0;
  double3 acc = double3(0.0), accMis = double3(0.0);
  for(int k = 0; k < NS; ++k)
  {
    const float3             xi = float3(rnd(seed), rnd(seed), rnd(seed));
    const bsdf::SampleResult r  = bsdf::sample(S.m, S.v, xi, tab);
    if(r.event == bsdf::kEventNone)
      continue;
    ++valid;
    acc += double3(r.weight);
    accMis += double3(r.weight) * double(r.pdf / (r.pdf + pl));  // the BSDF-side balance weight
  }

  float maxDirac = 0.0;
  for(int k = 0; k < 4000; ++k)
  {
    const float  z  = 1.0 - 2.0 * rnd(seed);
    const float  ph = 6.2831853 * rnd(seed);
    const float3 Lw2 =
        S.m.core.frame.toWorld(float3(sqrt(max(0.0, 1.0 - z * z)) * cos(ph), sqrt(max(0.0, 1.0 - z * z)) * sin(ph), z));
    const float3 a = bsdf::evaluate(S.m, S.v, Lw2, tab);
    const float3 b = bsdf::evaluateMis(S.m, S.v, Lw2, bsdf::kDirac, tab).value;
    for(int c = 0; c < 3; ++c)
      maxDirac = max(maxDirac, abs(a[c] - b[c]) / (1e-3 + abs(a[c])));
  }

  float minSel = 1.0;
  for(int g = 0; g < bsdf::kLobeCount; ++g)
    minSel = min(minSel, bsdf::lobeSelection(S.v, g));

  double zMax = 0.0;
  if(S.m.retroreflection > 0.0)
  {
    double binQ[NB * NB];
    double binN[NB * NB];
    for(int k = 0; k < NB * NB; ++k)
    {
      binQ[k] = 0.0;
      binN[k] = 0.0;
    }
    for(int i = 0; i < NT; ++i)
    {
      const double w = cellWeight(i);
      for(int j = 0; j < NP; ++j)
      {
        const float3 L = localDir(i, j);
        binQ[cellOf(L)] += double(bsdf::evaluateMis(S.m, S.v, S.m.core.frame.toWorld(L), bsdf::kDirac, tab).pdf) * w;
      }
    }
    uint seed2 = 4242u + uint(presetId);
    for(int k = 0; k < NS; ++k)
    {
      const bsdf::SampleResult r = bsdf::sample(S.m, S.v, float3(rnd(seed2), rnd(seed2), rnd(seed2)), tab);
      if(r.event != bsdf::kEventNone)
        binN[cellOf(S.m.core.frame.toLocal(r.L))] += 1.0;
    }
    for(int k = 0; k < NB * NB; ++k)
      zMax = max(zMax, abs(binN[k] / NS - binQ[k]) / sqrt(max(binQ[k], 1.0e-6) / NS));
  }

  outBuf[0]  = float(E0.x);
  outBuf[1]  = float(E0.y);
  outBuf[2]  = float(E0.z);
  outBuf[3]  = float(acc.x / NS);
  outBuf[4]  = float(acc.y / NS);
  outBuf[5]  = float(acc.z / NS);
  outBuf[6]  = float(E1.x + accMis.x / NS);
  outBuf[7]  = float(E1.y + accMis.y / NS);
  outBuf[8]  = float(E1.z + accMis.z / NS);
  outBuf[9]  = float(P);
  outBuf[10] = float(double(valid) / NS);
  outBuf[11] = maxDirac;
  outBuf[12] = minSel;
  outBuf[13] = float(zMax);
}

// The albedo of the single-scattering GGX BRDF with F = 1, by quadrature, from the specification's own formula
float exactGgxAlbedo(float3 V, float alpha)
{
  double sum = 0.0;
  for(int i = 0; i < NT; ++i)
  {
    const double w = cellWeight(i);
    for(int j = 0; j < NP; ++j)
      sum += double(spec::specularBrdfCos(float3(0, 0, 1), V, localDir(i, j), alpha, 0.0, float3(1, 0, 0))) * w;
  }
  return float(sum);
}

// in: roughness, view. out: [0] integral of evaluate, [1] mean weight of sample(), [2] the albedo E of the GGX lobe.
void testFurnace(float roughness, int viewIdx)
{
  spec::Material s = spec::makeMaterial();
  s.baseColor      = float3(1.0);
  s.metallic       = 1.0;
  s.roughness      = roughness;
  const float  z   = kViewZ[viewIdx];
  const float3 V   = float3(sqrt(1.0 - z * z) * cos(0.4), sqrt(1.0 - z * z) * sin(0.4), z);
  const float  E   = exactGgxAlbedo(V, roughness * roughness);
  s.albedoGgx      = E;

  bsdf::Material m   = prepare(s);
  bsdf::View     v   = bsdf::makeView(m, V, albedosOf(s));
  double         sum = 0.0;
  for(int i = 0; i < NT; ++i)
  {
    const double w = cellWeight(i);
    for(int j = 0; j < NP; ++j)
      sum += double(bsdf::evaluate(m, v, localDir(i, j), bsdf::NoAlbedoTable()).x) * w;
  }
  uint   seed = 5u + uint(viewIdx);
  double acc  = 0.0;
  for(int k = 0; k < NS; ++k)
    acc += double(bsdf::sample(m, v, float3(rnd(seed), rnd(seed), rnd(seed)), bsdf::NoAlbedoTable()).weight.x);
  outBuf[0] = float(sum);
  outBuf[1] = float(acc / NS);
  outBuf[2] = E;
}

// A white, clear dielectric boundary between two media (index etaV on the side of the view, etaL on the other): it absorbs nothing, so
// the albedo of the whole sampler, the reflection plus the transmission, is 1 (a rough one loses a little to masking, there being no
// multiple scattering in the transmitting lobe). Between two media of the same index the light goes straight through.
// in: case, roughness, view. out: [0] the mean weight of sample(), [1] the share of the samples that are not absorbed, [2] the integral of
// evaluate (the part of the albedo that has a density; what is missing is a delta), [3] the share of samples that are delta, [4] their
// mean weight, [5] the largest distance of a delta direction from -V. The white boundary has the base color `tint`.
void testGlass(int which, float roughness, int viewIdx, float tint)
{
  const float etaV[4] = { 1.0, 1.5, 1.5, 1.0 };
  const float etaL[4] = { 1.5, 1.0, 1.33, 1.0 };
  const float baseIor[4] = { 1.5, 1.5, 1.5, 1.0 };  // the Fresnel of the reflection: ior 1 reflects nothing but at grazing angles
  spec::Material s   = spec::makeMaterial();
  s.baseColor        = float3(tint);
  s.metallic         = 0.0;
  s.roughness        = roughness;
  s.ior              = baseIor[which];
  s.specular         = 1.0;
  s.transmission     = 1.0;
  s.volume           = true;
  s.etaV             = etaV[which];
  s.etaL             = etaL[which];
  s.albedoGgx        = -1.0;
  s.albedoCoat       = -1.0;
  s.albedoSheen      = -1.0;
  const float    z   = kViewZ[viewIdx];
  const float3   V   = float3(sqrt(1.0 - z * z) * cos(0.4), sqrt(1.0 - z * z) * sin(0.4), z);
  bsdf::Material m   = prepare(s);
  bsdf::View     v   = bsdf::makeView(m, V, albedosOf(s));
  double         sum = 0.0;
  for(int i = 0; i < NT; ++i)
  {
    const double w = cellWeight(i);
    for(int j = 0; j < NP; ++j)
      sum += double(bsdf::evaluate(m, v, m.core.frame.toWorld(localDir(i, j)), bsdf::NoAlbedoTable()).x) * w;
  }
  uint   seed  = 31u + uint(which) * 7u + uint(viewIdx);
  double acc   = 0.0;
  int    valid = 0, delta = 0;
  double deltaWeight = 0.0;
  float  deltaDir    = 0.0;
  for(int k = 0; k < NS; ++k)
  {
    const bsdf::SampleResult r = bsdf::sample(m, v, float3(rnd(seed), rnd(seed), rnd(seed)), bsdf::NoAlbedoTable());
    if(r.event == bsdf::kEventNone)
      continue;
    ++valid;
    acc += double(r.weight.x);
    if(r.pdf == bsdf::kDirac)
    {
      ++delta;
      deltaWeight += double(r.weight.x);
      deltaDir = max(deltaDir, length(m.core.frame.toLocal(r.L) + v.V));
    }
  }
  outBuf[0] = float(acc / NS);
  outBuf[1] = float(double(valid) / NS);
  outBuf[2] = float(sum);
  outBuf[3] = float(double(delta) / NS);
  outBuf[4] = delta > 0 ? float(deltaWeight / delta) : 0.0;
  outBuf[5] = deltaDir;
}

// The environment of a white furnace: every direction sends the radiance 1
struct FurnaceEnvironment : bsdf::IEnvironment
{
  float3 diffuse(float3 n) { return float3(1.0); }
  float3 glossy(float3 dir, float perceptualRoughness) { return float3(1.0); }
};

// The albedos the renderer's tables hold, by quadrature of the lobes' own terms: E and B of the base specular (with F = 1, and
// the share of it that Schlick's (1 - V.H)^5 carries), E of the coat at the coat normal, E of the Charlie sheen
bsdf::Albedos tableAlbedos(bsdf::Material m, float3 Vworld, out float ggxB)
{
  const bsdf::View v0 = bsdf::makeView(m, Vworld, bsdf::noAlbedos());
  const float3     V  = v0.V;
  double           E = 0.0, B = 0.0, Ec = 0.0, Es = 0.0;
  for(int i = 0; i < NT; ++i)
  {
    const double w = cellWeight(i);
    for(int j = 0; j < NP; ++j)
    {
      const float3 L = m.core.frame.toLocal(localDir(i, j));
      if(L.z > 0.0)
      {
        const bsdf::Reflective r = bsdf::reflectiveTerms(m, v0, V, L);
        E += double(r.ggx) * w;
        B += double(r.ggx * pow(1.0 - r.VdotH, 5.0)) * w;
        if(bsdf::max3(m.sheenColor) > 0.0)
        {
          const float3 H = normalize(V + L);
          Es += double(bsdf::charlieD(m.alphaSheen, H.z) * bsdf::charlieVisibility(m.alphaSheen, V.z, L.z) * L.z) * w;
        }
      }
      // the table holds E at |V.Nc|: a view behind the coat's plane is read as its mirror image in the plane
      const float NcL = dot(m.Nc, L), NcV = dot(m.Nc, V);
      if(m.clearcoat > 0.0 && NcL > 0.0 && NcV != 0.0)
      {
        const float3 Vm = NcV > 0.0 ? V : V - 2.0 * NcV * m.Nc;
        const float3 H  = normalize(Vm + L);
        Ec += double(bsdf::ggxD(m.alphaCoat, H, m.Nc) * bsdf::ggxVisibility(m.alphaCoat, abs(NcV), NcL) * NcL) * w;
      }
    }
  }
  bsdf::Albedos a;
  a.ggx   = float(E);
  a.ggxW  = float(B);
  a.coat  = float(Ec);
  a.sheen = float(Es);
  ggxB    = float(B);
  return a;
}

// The rasterizer's light (bsdf::ambient) against the integral of the lobes, in a white furnace, with the albedos of the tables exact.
// The rasterizer treats a surface as a thin wall (thickness 0).
// in: preset, view. out: [0..2] integral of the four reflecting lobes, [3..5] ambient() with nothing behind the surface,
// [6..8] integral of the two transmitting lobes, [9..11] what a radiance of 1 behind it adds to ambient().
void testAmbient(int presetId, int viewIdx)
{
  const ExactTable tab = makeExactTable(tableRoughness(makeSetup(preset(presetId), viewIdx).m));
  Setup          S    = makeSetup(preset(presetId), viewIdx);
  bsdf::Material m    = S.m;
  m.thickness         = 0.0;
  const float3     Vw = m.core.frame.toWorld(S.v.V);
  float            B;
  const bsdf::View v  = bsdf::makeView(m, Vw, tableAlbedos(m, Vw, B));
  double3          Qr = double3(0.0), Qt = double3(0.0);
  for(int i = 0; i < NT; ++i)
  {
    const double w = cellWeight(i);
    for(int j = 0; j < NP; ++j)
    {
      const float3 Lw = localDir(i, j);
      const float3 r  = bsdf::evaluateReflection(m, v, Lw, tab);
      Qr += double3(r) * w;
      Qt += double3(bsdf::evaluate(m, v, Lw, tab) - r) * w;
    }
  }
  FurnaceEnvironment env;
  const float3       a0 = bsdf::ambient(m, v, B, env, float3(0.0), float3(0.0));
  const float3       a1 = bsdf::ambient(m, v, B, env, float3(1.0), float3(1.0));
  for(int c = 0; c < 3; ++c)
  {
    outBuf[0 + c] = float(Qr[c]);
    outBuf[3 + c] = a0[c];
    outBuf[6 + c] = float(Qt[c]);
    outBuf[9 + c] = a1[c] - a0[c];
  }
}

// An environment that answers with the direction it was asked about. A white metal with the exact albedos reflects the light of the
// direction its lobe looks along and nothing else (its specular albedo, with the multiple-scattering compensation, is exactly 1), so what
// ambient() returns for it is that direction.
struct DirectionEnvironment : bsdf::IEnvironment
{
  float3 diffuse(float3 n) { return n; }
  float3 glossy(float3 dir, float perceptualRoughness) { return dir; }
};

// The mirror direction of V about n, written out: reflect(-V, n)
float3 mirrorOf(float3 V, float3 n)
{
  return 2.0 * dot(V, n) * n - V;
}

// The direction each lobe of bsdf::ambient looks the environment up along, against the specification's own recipes.
//   0 isotropic metal: the mirror direction of V about N
//   1 the same with KHR_materials_retroreflection 0.5: halfway to V itself
//   2 anisotropic metal: the Khronos Sample Renderer's bent normal (ibl.glsl, getIBLRadianceAnisotropy)
//   3 metal under a tilted clearcoat: the base along N, the coat along the coat normal, with the coat's weight kc E_c MS
//   4 diffuse and diffuse transmission, no specular: the cosine-blurred environment along N and along -N
//   5 a chromatic sheen over the coated metal: the sheen's environment along the mirror direction, the base under what it leaves
//   6 a thin-film glass (no diffuse to hide behind): the film's reflectance times the albedo E, with the multiple scattering
// in: case, view. out: [0..2] ambient(), [3..5] what the recipe gives.
void testDirections(int which, int viewIdx)
{
  spec::Material s = spec::makeMaterial();
  s.baseColor      = float3(1.0);
  s.metallic       = 1.0;
  s.roughness      = 0.5;
  const float  z   = kViewZ[viewIdx];
  const float3 V   = float3(sqrt(1.0 - z * z) * cos(0.4), sqrt(1.0 - z * z) * sin(0.4), z);
  const float3 N   = float3(0, 0, 1);
  if(which == 1)
    s.retroreflection = 0.5;
  if(which == 2)
  {
    s.anisotropy = 0.6;
    s.T          = float3(0.6, 0.8, 0.0);
  }
  if(which == 3)
  {
    s.clearcoat          = 1.0;
    s.clearcoatRoughness = 0.22;
    s.Nc                 = normalize(float3(0.2, 0.1, 1.0));
  }
  if(which == 5)
  {
    s.clearcoat          = 1.0;
    s.clearcoatRoughness = 0.22;
    s.Nc                 = normalize(float3(0.2, 0.1, 1.0));
    s.sheenColor         = float3(0.5, 0.3, 0.1);
    s.sheenRoughness     = 0.5;
  }
  if(which == 6)
  {
    s.metallic             = 0.0;
    s.baseColor            = float3(1.0);
    s.transmission         = 1.0;
    s.iridescence          = 0.8;
    s.iridescenceIor       = 1.3;
    s.iridescenceThickness = 400.0;
  }
  if(which == 4)
  {
    s.metallic                 = 0.0;
    s.baseColor                = float3(0.8, 0.5, 0.3);
    s.specular                 = 0.0;
    s.diffuseTransmission      = 0.6;
    s.diffuseTransmissionColor = float3(0.9, 0.7, 0.5);
  }
  bsdf::Material       m = prepare(s);
  float                B;
  const bsdf::View     v = bsdf::makeView(m, V, tableAlbedos(m, V, B));
  DirectionEnvironment env;
  const float3         got  = bsdf::ambient(m, v, B, env, float3(0.0), float3(1.0));
  const float3         R    = mirrorOf(V, N);
  float3               want = R;
  if(which == 1)
    want = lerp(R, V, 0.5);
  if(which == 2)
  {
    const float3 Bd     = cross(N, s.T);
    const float3 aniTan = cross(Bd, V);
    const float3 aniNrm = cross(aniTan, Bd);
    const float  bend   = 1.0 - s.anisotropy * (1.0 - s.roughness);
    const float3 bent   = normalize(lerp(aniNrm, N, bend * bend * bend * bend));
    want                = mirrorOf(V, bent);
  }
  if(which == 3 || which == 5)
  {
    const float NcV = dot(s.Nc, V);
    const float kc  = s.clearcoat * (0.04 + 0.96 * pow(1.0 - abs(NcV), 5.0));
    const float Ec  = v.albedo.coat;
    // a view behind the coat's plane does not see the coat: the coat's lobe has no value there
    const float3 coat = NcV > 0.0 ? kc * Ec * (1.0 + 0.04 * (1.0 / Ec - 1.0)) * mirrorOf(V, s.Nc) : float3(0.0);
    want              = (1.0 - kc) * R + coat;
    if(which == 5)
    {
      // what is under the sheen keeps 1 - E_s max(color); with the sheen's own light, channel by channel
      const float Es = v.albedo.sheen;
      want           = (1.0 - kc) * ((1.0 - 0.5 * Es) * R + s.sheenColor * Es * R) + coat;
    }
  }
  if(which == 6)
  {
    // a smooth glass of index 1.5 with a film: the dielectric's Fresnel mixed with the film's reflectance at the view, times E,
    // with the multiple scattering of F0 = 0.04
    const float  E = v.albedo.ggx;
    const float3 F = lerp(float3(0.04 * (E - B) + B), v.filmD * E, s.iridescence);
    want           = F * (1.0 + 0.04 * (1.0 / E - 1.0)) * R;
  }
  if(which == 4)
    want = s.baseColor * (1.0 - s.diffuseTransmission) * N - s.diffuseTransmission * s.diffuseTransmissionColor * N;
  for(int c = 0; c < 3; ++c)
  {
    outBuf[c]     = got[c];
    outBuf[3 + c] = want[c];
  }
}

// The materials of the truth table of bsdf::isMirror: a mirror metal by default (alpha 1e-6, as the host's floor leaves a smooth one)
bsdf::Material mirrorCase(int id)
{
  bsdf::Material m = {};
  m.core.alpha     = float2(1e-6);
  switch(id)
  {
    case 0:  // clear glass
      m.core.metallic = 0.0;
      m.transmission  = 1.0;
      break;
    case 1:  // the same, alpha 0.01
      m.core.metallic = 0.0;
      m.transmission  = 1.0;
      m.core.alpha    = float2(0.01);
      break;
    case 2:  // a smooth dielectric with a diffuse base (polished plastic): its diffuse lobe is not a mirror
      m.core.metallic = 0.0;
      break;
    case 3:  // a mirror metal
      break;
    case 4:  // metal under a rough coat
      m.clearcoat = 1.0;
      m.alphaCoat = 0.01;
      break;
    case 5:  // metal under a mirror coat
      m.clearcoat = 1.0;
      m.alphaCoat = 1e-6;
      break;
    case 6:  // metal with a sheen
      m.sheenColor = float3(0.5);
      m.alphaSheen = 1e-6;
      break;
    case 7:  // clear glass with a diffuse transmission weight: transmission 1 leaves nothing for it
      m.core.metallic            = 0.0;
      m.transmission             = 1.0;
      m.diffuseTransmission      = 0.5;
      m.diffuseTransmissionColor = float3(1.0);
      break;
    case 8:  // smooth glass, half transmissive: the other half is diffuse
      m.core.metallic = 0.0;
      m.transmission  = 0.5;
      break;
    case 9:  // anisotropic: one alpha narrow, the other not
      m.core.alpha = float2(1e-6, 0.01);
      break;
    case 10:  // alpha at the threshold
      m.core.alpha = float2(bsdf::kMirrorAlpha);
      break;
    case 11:  // just below it
      m.core.alpha = float2(0.99 * bsdf::kMirrorAlpha);
      break;
    case 12:  // metal under a faint rough coat: the coat's weight does not make it a mirror
      m.clearcoat = 0.3;
      m.alphaCoat = 0.01;
      break;
    case 13:  // a white mirror made with roughness 0, as the infinite plane does: makeMaterial floors it, nothing is absorbed
      m = bsdf::makeMaterial(float3(1.0), 1.0, 0.0, float3(0, 0, 1));
      break;
  }
  return m;
}

// in: case, view. out: [0] bsdf::isMirror, [1] the albedo (the mean luminance weight of the sampler), [2] the energy the light side of the MIS carries
// for a light sampled uniformly over the sphere, as a share of the albedo: the mean of value / density over the BSDF's own samples, which
// resolves a lobe a quadrature cannot. A mirror's share is what next-event estimation would add: 1.5e-3 of the albedo at the threshold, 1e-6 and less
// for a surface the host leaves smooth (the roughness floor 0.0014 is alpha 2e-6).
void testMirror(int id, int viewIdx)
{
  bsdf::Material   m = mirrorCase(id);
  const float      z = kViewZ[viewIdx];
  const float3     V = float3(sqrt(1.0 - z * z) * cos(0.4), sqrt(1.0 - z * z) * sin(0.4), z);
  const bsdf::View v = bsdf::makeView(m, V, bsdf::noAlbedos());
  outBuf[0]          = bsdf::isMirror(m) ? 1.0 : 0.0;
  uint        seed   = 11u + uint(id) * 7u + uint(viewIdx);
  double      alb = 0.0, lightSide = 0.0;
  const float pl = 1.0 / (4.0 * spec::PI);
  for(int k = 0; k < NS; ++k)
  {
    const bsdf::SampleResult r = bsdf::sample(m, v, float3(rnd(seed), rnd(seed), rnd(seed)), bsdf::NoAlbedoTable());
    if(r.event == bsdf::kEventNone)
      continue;
    alb += double(dot(r.weight, float3(1.0 / 3.0)));
    if(r.pdf > 0.0)  // a delta has no light side
    {
      const bsdf::MisResult e = bsdf::evaluateMis(m, v, r.L, pl, bsdf::NoAlbedoTable());
      lightSide += double(dot(e.value, float3(1.0 / 3.0))) / double(e.pdf);
    }
  }
  outBuf[1] = float(alb / NS);
  outBuf[2] = float(lightSide / max(alb, 1e-30));
  outBuf[3] = v.sheenScale;  // noAlbedos: the sheen's albedo is not provided
  outBuf[4] = v.selSheen;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid: SV_DispatchThreadID)
{
  const int kind = int(inBuf[0]);
  if(kind == KIND_LOBE)
    testLobe(int(inBuf[1]), int(inBuf[2]), int(inBuf[3]));
  else if(kind == KIND_MIX)
    testMix(int(inBuf[1]), int(inBuf[2]));
  else if(kind == KIND_FURNACE)
    testFurnace(inBuf[1], int(inBuf[2]));
  else if(kind == KIND_GLASS)
    testGlass(int(inBuf[1]), inBuf[2], int(inBuf[3]), inBuf[4]);
  else if(kind == KIND_AMBIENT)
    testAmbient(int(inBuf[1]), int(inBuf[2]));
  else if(kind == KIND_DIRECTIONS)
    testDirections(int(inBuf[1]), int(inBuf[2]));
  else if(kind == KIND_MIRROR)
    testMirror(int(inBuf[1]), int(inBuf[2]));
}

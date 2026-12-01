/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// The material presets of the BSDF tests, by their glTF parameters (spec::Material), and with BSDF_NEW defined the
// preparation of the new BSDF's material from them, as the renderer's evaluateMaterial() will do it.

#include "spec_oracle.h.slang"

#ifdef BSDF_NEW
#include "bsdf/bsdf.h.slang"
#endif

uint pcgNext(inout uint s)
{
  s      = s * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
float rnd(inout uint s)
{
  return float(pcgNext(s) >> 8) * (1.0 / 16777216.0);
}

#define PRESET_COUNT 32

float3 tiltedNormal()
{
  return normalize(float3(0.5, 0.1, 0.85));  // about 33 degrees from the shading normal
}

spec::Material preset(int id)
{
  spec::Material m = spec::makeMaterial();  // dielectric, base color (0.8, 0.5, 0.3), roughness 0.7
  switch(id)
  {
    case 1:  // metal
      m.baseColor = float3(0.9, 0.6, 0.3);
      m.metallic  = 1.0;
      m.roughness = 0.4;
      break;
    case 2:  // metallic 0.5
      m.metallic  = 0.5;
      m.roughness = 0.5;
      break;
    case 3:  // KHR_materials_ior and _specular: the largest component of the color is not red
      m.ior           = 1.8;
      m.specular      = 0.6;
      m.specularColor = float3(0.4, 1.0, 0.5);
      break;
    case 4:  // KHR_materials_specular: the color factor may exceed 1, the product with F0 is clamped to 1
      m.ior           = 2.4;
      m.specular      = 0.8;
      m.specularColor = float3(8.0, 4.0, 2.0);
      break;
    case 5:  // clearcoat, Nc == N
      m.clearcoat          = 1.0;
      m.clearcoatRoughness = 0.4;
      break;
    case 6:  // clearcoat with its own normal
      m.clearcoat          = 1.0;
      m.clearcoatRoughness = 0.4;
      m.Nc                 = tiltedNormal();
      break;
    case 7:  // the coat's index does not depend on the base index
      m.clearcoat          = 0.8;
      m.clearcoatRoughness = 0.3;
      m.ior                = 1.8;
      break;
    case 8:  // sheen
      m.sheenColor     = float3(0.8, 0.5, 0.3);
      m.sheenRoughness = 0.5;
      break;
    case 9:  // narrow sheen
      m.sheenColor     = float3(0.8, 0.5, 0.3);
      m.sheenRoughness = 0.15;
      break;
    case 10:  // diffuse transmission
      m.diffuseTransmission      = 0.6;
      m.diffuseTransmissionColor = float3(0.9, 0.7, 0.2);
      break;
    case 11:  // all layers
      m.metallic                 = 0.3;
      m.ior                      = 1.4;
      m.specular                 = 0.8;
      m.specularColor            = float3(0.6, 0.9, 1.0);
      m.clearcoat                = 0.5;
      m.clearcoatRoughness       = 0.5;
      m.Nc                       = tiltedNormal();
      m.sheenColor               = float3(0.4, 0.4, 0.8);
      m.sheenRoughness           = 0.6;
      m.diffuseTransmission      = 0.3;
      m.diffuseTransmissionColor = float3(0.5, 0.9, 0.6);
      break;
    case 12:  // KHR_materials_anisotropy on a half metal
      m.metallic   = 0.5;
      m.roughness  = 0.4;
      m.anisotropy = 0.7;
      m.T          = normalize(float3(0.8, 0.6, 0.0));
      break;
    case 13:  // retroreflection, metal
      m.baseColor       = float3(0.9, 0.6, 0.3);
      m.metallic        = 1.0;
      m.roughness       = 0.4;
      m.retroreflection = 0.5;
      break;
    case 14:  // retroreflection, dielectric
      m.retroreflection = 0.5;
      break;
    case 15:  // KHR_materials_ior 0: the Fresnel term is 1 for every direction
      m.ior = 0.0;
      break;
    case 16:  // KHR_materials_transmission, thin-walled
      m.transmission = 0.8;
      m.roughness    = 0.35;
      break;
    case 17:  // transmission through a volume boundary, entering glass
      m.transmission = 1.0;
      m.roughness    = 0.35;
      m.volume       = true;
      m.etaV         = 1.0;
      m.etaL         = 1.5;
      break;
    case 18:  // iridescence over a dielectric and a metal
      m.metallic             = 0.4;
      m.iridescence          = 0.8;
      m.iridescenceIor       = 1.3;
      m.iridescenceThickness = 350.0;
      break;
    case 19:  // leaving glass with specular < 1: at total internal reflection F90 is not scaled by `specular` (SPC-5)
      m.transmission = 1.0;
      m.roughness    = 0.35;
      m.specular     = 0.6;
      m.volume       = true;
      m.etaV         = 1.5;
      m.etaL         = 1.0;
      break;
    case 20:  // glass into water
      m.transmission = 0.7;
      m.roughness    = 0.3;
      m.volume       = true;
      m.etaV         = 1.5;
      m.etaL         = 1.33;
      break;
    case 21:  // the transmission overrides the diffuse transmission (DT-4)
      m.transmission             = 0.5;
      m.diffuseTransmission      = 0.6;
      m.diffuseTransmissionColor = float3(0.9, 0.7, 0.2);
      m.roughness                = 0.4;
      break;
    case 22:  // a metal absorbs the refracted light: the transmission has no effect (TR-4)
      m.metallic     = 1.0;
      m.transmission = 1.0;
      m.roughness    = 0.4;
      break;
    case 23:  // a coat and a sheen over a transmitting base
      m.transmission       = 0.5;
      m.roughness          = 0.3;
      m.clearcoat          = 0.6;
      m.clearcoatRoughness = 0.3;
      m.Nc                 = tiltedNormal();
      m.sheenColor         = float3(0.5, 0.5, 0.9);
      m.sheenRoughness     = 0.4;
      break;
    case 24:  // anisotropy, retroreflection and iridescence applied to the same BRDFs (RR-3)
      m.metallic             = 0.5;
      m.roughness            = 0.4;
      m.anisotropy           = 0.6;
      m.T                    = normalize(float3(0.3, 0.9, 0.0));
      m.retroreflection      = 0.4;
      m.iridescence          = 0.7;
      m.iridescenceThickness = 250.0;
      break;
    case 25:  // iridescence with KHR_materials_specular (IRI-2), under a clearcoat that adds no interface (IRI-7)
      m.clearcoat            = 0.5;
      m.clearcoatRoughness   = 0.3;
      m.iridescence          = 1.0;
      m.iridescenceIor       = 1.8;
      m.iridescenceThickness = 500.0;
      m.specular             = 0.7;
      m.specularColor        = float3(1.0, 0.6, 0.3);
      m.ior                  = 1.7;
      break;
    case 26:  // a transmitting thin-walled material with a high index and a specular color
      m.transmission  = 1.0;
      m.roughness     = 0.5;
      m.ior           = 2.4;
      m.specularColor = float3(1.0, 0.8, 0.6);
      break;
    case 27:  // a thin film whose reflectance exceeds 1 at grazing angles, on both BRDFs: the composition clamps it (IRI-5)
      m.baseColor            = float3(0.9, 0.6, 0.3);
      m.metallic             = 0.5;
      m.ior                  = 2.4;
      m.specularColor        = float3(5.3, 3.5, 1.8);  // the dielectric's f0 is then the metal's, (0.9, 0.6, 0.3)
      m.roughness            = 0.4;
      m.iridescence          = 1.0;
      m.iridescenceIor       = 1.8;
      m.iridescenceThickness = 250.0;
      break;
    case 29:  // authored as a ceramic: specular 0 and a nearly mirror clearcoat (alpha 0.01), the base is all diffuse
      m.baseColor          = float3(0.8, 0.8, 0.8);
      m.roughness          = 1.0;
      m.specular           = 0.0;
      m.clearcoat          = 1.0;
      m.clearcoatRoughness = 0.1;
      break;
    case 30:  // authored as black rubber: a dark diffuse base, specular 0, a rough coat
      m.baseColor          = float3(0.05, 0.05, 0.05);
      m.roughness          = 1.0;
      m.specular           = 0.0;
      m.clearcoat          = 1.0;
      m.clearcoatRoughness = 0.447;
      break;
    case 31:  // leaving rough glass with specular 0: f0 = f90 = 0, yet the tilted microfacets reach total internal reflection (SPC-5)
      m.transmission = 1.0;
      m.roughness    = 0.8;
      m.specular     = 0.0;
      m.volume       = true;
      m.etaV         = 1.5;
      m.etaL         = 1.0;
      break;
    case 28:  // a broad sheen, where the v-cavity of the sampler matters most
      m.sheenColor     = float3(0.9, 0.9, 0.9);
      m.sheenRoughness = 1.0;
      m.roughness      = 0.3;
      break;
  }
  return m;
}

// Directional albedos the implementation reads from its tables. The comparison gives both sides the same smooth value.
void setAlbedos(inout spec::Material m, float3 V)
{
  m.albedoGgx   = 0.5 + 0.4 * V.z;
  m.albedoCoat  = 0.4 + 0.5 * abs(dot(V, m.Nc));
  m.albedoSheen = 0.2 + 0.3 * V.z;
}

#ifdef BSDF_NEW
// The preparation of the material from the glTF parameters, as the renderer's evaluateMaterial() will do it
bsdf::Material prepare(spec::Material s)
{
  const float3   N           = float3(0, 0, 1);
  bsdf::Material m           = {};
  m.core.frame               = bsdf::makeFrame(N, s.T);
  m.core.baseColor           = s.baseColor;
  m.diffuseColor             = s.baseColor;
  m.core.metallic            = s.metallic;
  m.core.alpha               = bsdf::anisotropicAlpha(s.roughness * s.roughness, s.anisotropy);
  m.f0                       = min(float3(bsdf::dielectricF0(s.ior)) * s.specularColor, float3(1.0)) * s.specular;
  m.f90                      = s.specular;
  m.thickness                = s.volume ? 1.0 : 0.0;
  m.eta                      = float2(s.etaV, s.etaL);
  m.transmission             = s.transmission;
  m.transmissionColor        = s.baseColor;
  m.diffuseTransmission      = s.diffuseTransmission;
  m.diffuseTransmissionColor = s.diffuseTransmissionColor;
  m.clearcoat                = s.clearcoat;
  m.alphaCoat                = s.clearcoatRoughness * s.clearcoatRoughness;
  m.Nc                       = m.core.frame.toLocal(s.Nc);
  m.sheenColor               = s.sheenColor;
  m.alphaSheen               = s.sheenRoughness * s.sheenRoughness;
  m.iridescence              = s.iridescence;
  m.iridescenceIor           = s.iridescenceIor;
  m.iridescenceThickness     = s.iridescenceThickness;
  m.retroreflection          = s.retroreflection;
  return m;
}

bsdf::Albedos albedosOf(spec::Material s)
{
  bsdf::Albedos a;
  a.ggx   = s.albedoGgx;
  a.ggxW  = -1.0;  // the coupling of the diffuse is not what these presets test
  a.coat  = s.albedoCoat;
  a.sheen = s.albedoSheen;
  return a;
}
#endif

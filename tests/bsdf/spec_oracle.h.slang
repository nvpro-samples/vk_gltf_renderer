/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// spec_oracle: the glTF 2.0 material specification as one function, spec::evaluate(material, V, L).
//
// A transcription of Appendix B and of KHR_materials_{ior, specular, clearcoat, sheen, transmission, volume,
// diffuse_transmission, anisotropy, iridescence, retroreflection} (KhronosGroup/glTF commit af9ae98), written from the
// texts with the specification's own names and structure (mix, fresnel_mix, rgb_mix, fresnel_coat). It shares no code
// with shaders/bsdf or nvpro_core2, so a test that compares a BSDF with it compares two readings of the specification.
//
// Not a renderer: slow, scalar, no sampling. The shading frame is fixed to N = (0, 0, 1). The result is cosine-weighted,
// f(V, L) |N.L| (the cosine of a layer is taken with that layer's normal: Nc for the clearcoat).
//
// Where the specification leaves a choice, the choice is made here, once, and marked [C]; tests/bsdf/CONFORMANCE.md
// has the rows. Marked places:
//   [C TR-6]  Fresnel of a lobe that transmits is taken at N.V (the specification defines no half vector for it);
//   [C IRI-5] iridescent Fresnel is clamped to [0, 1] (the reference algorithm can exceed 1);
//   [C AN-3]  anisotropic visibility is not clamped to 1 (the extension's sample code does);
//   [C SH-4]  the sheen albedo scaling is the V-only form the extension allows.
//
// Inputs the specification leaves to the implementation come in as numbers, not as computations: the directional
// albedos of the multiple-scattering compensation (suggested by Appendix B) and of the sheen.

namespace spec {

static const float PI = 3.14159265358979323846;

float chi(float x)  // chi+: 1 if x > 0, else 0
{
  return x > 0.0 ? 1.0 : 0.0;
}
float sq(float x)
{
  return x * x;
}
float pow5(float x)
{
  return x * x * x * x * x;
}
float max_value(float3 c)  // KHR_materials_specular
{
  return max(c.r, max(c.g, c.b));
}

struct Material
{
  // Metallic-roughness
  float3 baseColor;
  float  metallic;
  float  roughness;  // perceptual, alpha = roughness^2
  // KHR_materials_ior (0 = the specular-glossiness mode: infinite index)
  float ior;
  // KHR_materials_specular
  float  specular;
  float3 specularColor;
  // KHR_materials_clearcoat
  float  clearcoat;
  float  clearcoatRoughness;
  float3 Nc;
  // KHR_materials_sheen
  float3 sheenColor;
  float  sheenRoughness;
  // KHR_materials_transmission, KHR_materials_volume
  float transmission;
  bool  volume;  // thickness > 0: a volume boundary that refracts; else thin-walled
  float etaV;    // index of the medium on the side of V (volume only)
  float etaL;    // index of the medium on the other side
  // KHR_materials_diffuse_transmission
  float  diffuseTransmission;
  float3 diffuseTransmissionColor;
  // KHR_materials_anisotropy: strength and the unit tangent along which the highlight stretches
  float  anisotropy;
  float3 T;
  // KHR_materials_iridescence
  float iridescence;
  float iridescenceIor;
  float iridescenceThickness;  // nm
  // KHR_materials_retroreflection
  float retroreflection;
  // Provided by the implementation under test (not specified): directional albedos for the multiple-scattering
  // compensation (<= 0: single scattering) and for the sheen scaling
  float albedoGgx;
  float albedoCoat;
  float albedoSheen;
};

Material makeMaterial()
{
  Material m                 = {};
  m.baseColor                = float3(0.8, 0.5, 0.3);
  m.metallic                 = 0.0;
  m.roughness                = 0.7;
  m.ior                      = 1.5;
  m.specular                 = 1.0;
  m.specularColor            = float3(1.0);
  m.Nc                       = float3(0, 0, 1);
  m.etaV                     = 1.0;
  m.etaL                     = 1.5;
  m.diffuseTransmissionColor = float3(1.0);
  m.T                        = float3(1, 0, 0);
  m.iridescenceIor           = 1.3;
  m.iridescenceThickness     = 400.0;
  m.albedoGgx                = -1.0;
  m.albedoCoat               = -1.0;
  return m;
}

// ------------------------------------------------------------------------------------------------
// Appendix B
// ------------------------------------------------------------------------------------------------

float D_GGX(float NdotH, float alpha)
{
  float a2 = alpha * alpha;
  float d  = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 * chi(NdotH) / (PI * d * d);
}
float V_GGX(float NdotL, float NdotV, float HdotL, float HdotV, float alpha)
{
  float a2 = alpha * alpha;
  return chi(HdotL) * chi(HdotV)
         / (2.0 * (abs(NdotV) * sqrt(a2 + (1.0 - a2) * NdotL * NdotL) + abs(NdotL) * sqrt(a2 + (1.0 - a2) * NdotV * NdotV)));
}

// KHR_materials_anisotropy, Implementation
float D_GGX_anisotropic(float NdotH, float TdotH, float BdotH, float at, float ab)
{
  float  a2 = at * ab;
  float3 f  = float3(ab * TdotH, at * BdotH, a2 * NdotH);
  float  w2 = a2 / dot(f, f);
  return a2 * w2 * w2 / PI;
}
float V_GGX_anisotropic(float NdotL, float NdotV, float BdotV, float TdotV, float TdotL, float BdotL, float at, float ab)
{
  float GGXV = NdotL * length(float3(at * TdotV, ab * BdotV, NdotV));
  float GGXL = NdotV * length(float3(at * TdotL, ab * BdotL, NdotL));
  return 0.5 / (GGXV + GGXL);  // [C AN-3] not clamped
}

// specular_brdf, times the cosine of its normal. The cosine of the rendering equation, N.L, is 0 for a light below the
// surface (the specification only has Heaviside factors on H.L and H.V; see CONFORMANCE.md CORE-10).
float specularBrdfCos(float3 N, float3 V, float3 L, float alpha, float anisotropy, float3 T)
{
  float NdotL = dot(N, L);
  float NdotV = abs(dot(N, V));
  if(NdotL <= 0.0 || NdotV <= 0.0)
    return 0.0;
  float3 H = normalize(V + L);
  if(dot(N, H) <= 0.0 || dot(H, L) <= 0.0 || dot(H, V) <= 0.0)
    return 0.0;
  float NdotH = dot(N, H);
  if(anisotropy == 0.0)
    return D_GGX(NdotH, alpha) * V_GGX(NdotL, NdotV, dot(H, L), dot(H, V), alpha) * NdotL;
  float  at = lerp(alpha, 1.0, anisotropy * anisotropy);
  float  ab = alpha;
  float3 B  = cross(N, T);
  return D_GGX_anisotropic(NdotH, dot(T, H), dot(B, H), at, ab)
         * V_GGX_anisotropic(NdotL, NdotV, dot(B, V), dot(T, V), dot(T, L), dot(B, L), at, ab) * NdotL;
}

// Appendix B: Schlick. Appendix B's multiple-scattering suggestion (Turquin 2019), given the lobe's albedo E.
float3 schlick(float3 f0, float3 f90, float VdotH)
{
  return f0 + (f90 - f0) * pow5(1.0 - abs(VdotH));
}
float3 turquin(float E, float3 f0)
{
  return (E > 0.0) ? float3(1.0) + f0 * (1.0 / E - 1.0) : float3(1.0);
}

// ------------------------------------------------------------------------------------------------
// KHR_materials_sheen, KHR_materials_iridescence (Implementation Notes of each)
// ------------------------------------------------------------------------------------------------

float sheen_distribution(float sheenRoughness, float NdotH)
{
  float alpha_g = sheenRoughness * sheenRoughness;
  float inv_r   = 1.0 / alpha_g;
  float cos2h   = NdotH * NdotH;
  float sin2h   = 1.0 - cos2h;
  return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * PI);
}
float sheen_l(float x, float alpha_g)
{
  float one_minus_alpha_sq = (1.0 - alpha_g) * (1.0 - alpha_g);
  float a                  = lerp(21.5473, 25.3245, one_minus_alpha_sq);
  float b                  = lerp(3.82987, 3.32435, one_minus_alpha_sq);
  float c                  = lerp(0.19823, 0.16801, one_minus_alpha_sq);
  float d                  = lerp(-1.97760, -1.27393, one_minus_alpha_sq);
  float e                  = lerp(-4.32054, -4.85967, one_minus_alpha_sq);
  return a / (1.0 + b * pow(x, c)) + d * x + e;
}
float lambda_sheen(float cos_theta, float alpha_g)
{
  return abs(cos_theta) < 0.5 ? exp(sheen_l(cos_theta, alpha_g)) :
                                exp(2.0 * sheen_l(0.5, alpha_g) - sheen_l(1.0 - cos_theta, alpha_g));
}
float sheen_visibility(float sheenRoughness, float NdotV, float NdotL)
{
  float alpha_g = sheenRoughness * sheenRoughness;
  float v       = 1.0 / ((1.0 + lambda_sheen(NdotV, alpha_g) + lambda_sheen(NdotL, alpha_g)) * (4.0 * NdotV * NdotL));
  // [C SH-7] The extension's text has no clamp (the Khronos Sample Renderer clamps the visibility to [0, 1], which only
  // changes it where both N.V and N.L are about 0.1 or less).
  return v;
}

float F_Schlick1(float f0, float cosTheta)
{
  return f0 + (1.0 - f0) * pow(1.0 - cosTheta, 5.0);
}
float3 F_Schlick3(float3 f0, float cosTheta)
{
  return f0 + (float3(1.0) - f0) * pow(1.0 - cosTheta, 5.0);
}
float IorToFresnel0(float transmittedIor, float incidentIor)
{
  return pow((transmittedIor - incidentIor) / (transmittedIor + incidentIor), 2.0);
}
float3 IorToFresnel0_v(float3 transmittedIor, float incidentIor)
{
  float3 q = (transmittedIor - float3(incidentIor)) / (transmittedIor + float3(incidentIor));
  return q * q;
}
float3 Fresnel0ToIor(float3 F0)
{
  float3 sqrtF0 = sqrt(F0);
  return (float3(1.0) + sqrtF0) / (float3(1.0) - sqrtF0);
}
float3 evalSensitivity(float OPD, float3 shift)
{
  float  phase = 2.0 * PI * OPD * 1.0e-9;
  float3 val   = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
  float3 pos   = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
  float3 vr    = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);

  float3 xyz = val * sqrt(2.0 * PI * vr) * cos(pos * phase + shift) * exp(-sq(phase) * vr);
  xyz.x += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift[0]) * exp(-4.5282e+09 * sq(phase));
  xyz /= 1.0685e-7;

  // GLSL: mat3 XYZ_TO_REC709 = mat3(3.2404542, -0.9692660, 0.0556434, -1.5371385, 1.8760108, -0.2040259,
  //                                 -0.4985314, 0.0415560, 1.0572252);  (column-major)
  float3 col0 = float3(3.2404542, -0.9692660, 0.0556434);
  float3 col1 = float3(-1.5371385, 1.8760108, -0.2040259);
  float3 col2 = float3(-0.4985314, 0.0415560, 1.0572252);
  return col0 * xyz.x + col1 * xyz.y + col2 * xyz.z;
}
float3 iridescent_fresnel(float outsideIor, float iridescenceIor, float3 baseF0, float iridescenceThickness, float cosTheta1)
{
  float3 F_iridescence = float3(0.0);

  float R0   = IorToFresnel0(iridescenceIor, outsideIor);
  float R12  = F_Schlick1(R0, cosTheta1);
  float T121 = 1.0 - R12;

  float sinTheta2Sq = pow(outsideIor / iridescenceIor, 2.0) * (1.0 - pow(cosTheta1, 2.0));
  float cosTheta2Sq = 1.0 - sinTheta2Sq;
  if(cosTheta2Sq < 0.0)
    return float3(1.0);
  float cosTheta2 = sqrt(cosTheta2Sq);

  float3 baseIor = Fresnel0ToIor(baseF0 + 0.0001);
  float3 R1      = IorToFresnel0_v(baseIor, iridescenceIor);
  float3 R23     = F_Schlick3(R1, cosTheta2);

  float OPD   = 2.0 * iridescenceIor * iridescenceThickness * cosTheta2;
  float phi12 = 0.0;
  if(iridescenceIor < outsideIor)
    phi12 = PI;
  float  phi21 = PI - phi12;
  float3 phi23 = float3(0.0);
  if(baseIor[0] < iridescenceIor)
    phi23[0] = PI;
  if(baseIor[1] < iridescenceIor)
    phi23[1] = PI;
  if(baseIor[2] < iridescenceIor)
    phi23[2] = PI;
  float3 phi = float3(phi21) + phi23;

  float3 R123 = clamp(R12 * R23, float3(1e-5), float3(0.9999));
  float3 r123 = sqrt(R123);
  float3 Rs   = sq(T121) * R23 / (float3(1.0) - R123);

  float3 C0 = R12 + Rs;
  float3 I  = C0;

  float3 Cm = Rs - T121;
  for(int m = 1; m <= 2; ++m)
  {
    Cm *= r123;
    float3 Sm = 2.0 * evalSensitivity(float(m) * OPD, float(m) * phi);
    I += Cm * Sm;
  }

  F_iridescence = max(I, float3(0.0));
  return F_iridescence;
}

// ------------------------------------------------------------------------------------------------
// KHR_materials_transmission and KHR_materials_volume: the microfacet BTDF (Implementation Notes), times |N.L|
// ------------------------------------------------------------------------------------------------

// Thin-walled: H_T = normalize(V - 2 (N.L) N + L), separable Smith G_T.
float btdfThinCos(float3 N, float3 V, float3 L, float alpha)
{
  float3 HT    = normalize(V - 2.0 * dot(N, L) * N + L);
  float  NdotL = dot(N, L), NdotV = dot(N, V), NdotH = dot(N, HT);
  float  a2 = alpha * alpha;
  float  D  = a2 * chi(NdotH) / (PI * sq(NdotH * NdotH * (a2 - 1.0) + 1.0));
  float  vl = chi(dot(HT, L) / NdotL) / (abs(NdotL) + sqrt(a2 + (1.0 - a2) * NdotL * NdotL));
  float  vv = chi(dot(HT, V) / NdotV) / (abs(NdotV) + sqrt(a2 + (1.0 - a2) * NdotV * NdotV));
  return vl * vv * D * abs(NdotL);
}

// Volume boundary: H_TR = -normalize(eta_i V + eta_o L), flipped to N.H > 0; the Walter et al. normalization.
float btdfVolumeCos(float3 N, float3 V, float3 L, float alpha, float etaI, float etaO)
{
  float3 H = normalize(etaI * V + etaO * L);
  if(dot(N, H) < 0.0)
    H = -H;
  float NdotL = dot(N, L), NdotV = dot(N, V), NdotH = dot(N, H);
  float HL = dot(H, L), HV = dot(H, V);
  float a2  = alpha * alpha;
  float D   = a2 * chi(NdotH) / (PI * sq(NdotH * NdotH * (a2 - 1.0) + 1.0));
  float GL  = 2.0 * abs(NdotL) * chi(HL / NdotL) / (abs(NdotL) + sqrt(a2 + (1.0 - a2) * NdotL * NdotL));
  float GV  = 2.0 * abs(NdotV) * chi(HV / NdotV) / (abs(NdotV) + sqrt(a2 + (1.0 - a2) * NdotV * NdotV));
  float den = sq(etaI * HV + etaO * HL);
  if(den <= 0.0)
    return 0.0;
  float btdf = abs(HL) * abs(HV) / (abs(NdotL) * abs(NdotV)) * sq(etaO) * GL * GV * D / den;
  return btdf * abs(NdotL);
}

// ------------------------------------------------------------------------------------------------
// The material
// ------------------------------------------------------------------------------------------------

// f0 and f90 of the dielectric Fresnel (KHR_materials_ior, KHR_materials_specular)
float3 dielectricF0(Material m)
{
  float f0 = sq((m.ior - 1.0) / (m.ior + 1.0));  // ior = 0: 1
  return min(float3(f0) * m.specularColor, float3(1.0)) * m.specular;
}

// dielectric_fresnel at the angle whose cosine is VdotH. A volume boundary seen from its denser side follows
// KHR_materials_volume: the Schlick term at the angle on the less dense side, and 1, not scaled by `specular`, at
// total internal reflection.
float3 dielectricFresnel(Material m, float VdotH, float NdotV)
{
  float3 f0 = dielectricF0(m), f90 = float3(m.specular);
  float  c = abs(VdotH);
  if(m.volume && m.etaV > m.etaL)
  {
    float sin2o = sq(m.etaV / m.etaL) * (1.0 - c * c);
    if(sin2o >= 1.0)
      return float3(1.0);
    c = sqrt(1.0 - sin2o);
  }
  float3 fr = f0 + (f90 - f0) * pow5(1.0 - c);
  // KHR_materials_iridescence: mix(specular_weight * fr, iridescent_f, iridescence), iridescent_fresnel taking
  // specular_weight * base_f0
  if(m.iridescence > 0.0)
  {
    float3 baseF0 = min(float3(sq((m.ior - 1.0) / (m.ior + 1.0))) * m.specularColor, float3(1.0));
    float3 irid   = iridescent_fresnel(1.0, m.iridescenceIor, m.specular * baseF0, m.iridescenceThickness, abs(NdotV));
    fr            = lerp(fr, min(irid, float3(1.0)), m.iridescence);  // [C IRI-5]
  }
  return fr;
}

float3 metalFresnel(Material m, float VdotH, float NdotV)
{
  float3 f = schlick(m.baseColor, float3(1.0), VdotH);
  if(m.iridescence > 0.0)
    f = lerp(f, min(iridescent_fresnel(1.0, m.iridescenceIor, m.baseColor, m.iridescenceThickness, abs(NdotV)), float3(1.0)),
             m.iridescence);
  return f;
}

// The two reflective BRDFs, dielectric and metal, for the view Vx (V, or the reflected view of retroreflection)
void reflectiveParts(Material m, float3 Vx, float3 L, out float3 dielectric, out float3 metal)
{
  dielectric     = float3(0.0);
  metal          = float3(0.0);
  const float3 N = float3(0, 0, 1);
  if(L.z <= 0.0 || Vx.z <= 0.0)
    return;
  float3 H = normalize(Vx + L);
  if(H.z <= 0.0)
    return;
  float VdotH = dot(Vx, H);
  float alpha = sq(m.roughness);

  float  spec = specularBrdfCos(N, Vx, L, alpha, m.anisotropy, m.T);
  float3 Fd   = dielectricFresnel(m, VdotH, Vx.z);
  float  wB   = 1.0 - max_value(Fd);  // KHR_materials_specular: the base is weighted by 1 - max_value(fresnel)

  // base = mix(mix(diffuse_brdf, diffuse_btdf, diffuseTransmission), specular_btdf * baseColor, transmission), its
  // reflecting part: the diffuse BRDF
  float3 diffuse = (1.0 - m.transmission) * (1.0 - m.diffuseTransmission) * m.baseColor * (1.0 / PI) * L.z;
  dielectric     = wB * diffuse + Fd * spec * turquin(m.albedoGgx, dielectricF0(m));
  metal          = metalFresnel(m, VdotH, Vx.z) * spec * turquin(m.albedoGgx, m.baseColor);
}

float3 evaluate(Material m, float3 V, float3 L)
{
  const float3 N = float3(0, 0, 1);
  if(V.z <= 0.0)
    return float3(0.0);

  // Reflecting BRDFs, with KHR_materials_retroreflection: mix(brdf, brdf evaluated at reflect(-V, N), w)
  float3 dielectric, metal;
  reflectiveParts(m, V, L, dielectric, metal);
  if(m.retroreflection > 0.0)
  {
    float3 dr, mr;
    reflectiveParts(m, float3(-V.x, -V.y, V.z), L, dr, mr);
    dielectric = lerp(dielectric, dr, m.retroreflection);
    metal      = lerp(metal, mr, m.retroreflection);
  }

  // The base layer that transmits, for a light below the surface [C TR-6]: weighted at N.V, never retroreflective
  if(L.z < 0.0)
  {
    float  wT       = 1.0 - max_value(dielectricFresnel(m, V.z, V.z));
    float3 diffuseT = (1.0 - m.transmission) * m.diffuseTransmission * m.diffuseTransmissionColor * (1.0 / PI) * (-L.z);
    float  alpha    = sq(m.roughness);
    float  btdf     = m.volume ? btdfVolumeCos(N, V, L, alpha, m.etaV, m.etaL) : btdfThinCos(N, V, L, alpha);
    dielectric += wT * (diffuseT + m.transmission * m.baseColor * btdf);
  }

  float3 material = lerp(dielectric, metal, m.metallic);

  // KHR_materials_sheen: sheenColor * sheen_brdf + material * sheen_albedo_scaling  [C SH-4]
  if(max_value(m.sheenColor) > 0.0)
  {
    float3 sheen = float3(0.0);
    if(L.z > 0.0)
    {
      float3 H = normalize(V + L);
      sheen = m.sheenColor * (sheen_distribution(m.sheenRoughness, H.z) * sheen_visibility(m.sheenRoughness, V.z, L.z) * L.z);
    }
    material = sheen + material * (1.0 - max_value(m.sheenColor) * m.albedoSheen);
  }

  // KHR_materials_clearcoat: mix(material, clearcoat_brdf, clearcoat * clearcoat_fresnel), the coat taking its cosine and
  // all its dot products with the clearcoat normal
  if(m.clearcoat > 0.0)
  {
    float  fc   = 0.04 + (1.0 - 0.04) * pow5(1.0 - abs(dot(V, m.Nc)));
    float  ac   = sq(m.clearcoatRoughness);
    float3 coat = float3(specularBrdfCos(m.Nc, V, L, ac, 0.0, m.T)) * turquin(m.albedoCoat, float3(0.04));
    material    = lerp(material, coat, m.clearcoat * fc);
  }
  return material;
}

}  // namespace spec

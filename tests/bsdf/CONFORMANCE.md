# glTF material conformance: clause-to-check matrix

What "conformant to the Khronos material PBR specification" means here, and which check proves each part of it.

**Sources.** The glTF 2.0 specification (`specification/2.0/Specification.adoc`, Appendix B and the Materials chapter) and
the READMEs of `KHR_materials_{ior, specular, clearcoat, sheen, transmission, volume, diffuse_transmission,
anisotropy, iridescence, dispersion, retroreflection, emissive_strength}`, all read at KhronosGroup/glTF commit
`af9ae98`. Not yet transcribed:
`KHR_texture_transform`, `KHR_materials_unlit`, the archived `KHR_materials_pbrSpecularGlossiness`.

**What the specification binds.** Only the structure of the material (which BRDFs are mixed, layered and weighted
how) is normative; the microfacet formulas are informative, and "any implementation that adheres to the rules for
mixing BRDFs is conformant". So conformance has three parts, and a row says which it is:

| Level | Meaning | What proves it |
|---|---|---|
| **N** | Normative text (MUST, SHALL, the material structure) | a check that fails when the rule is broken |
| **I** | A formula or code the specification prints as informative | a check against a transcription of that formula, written from the specification text, sharing no code with the shader |
| **C** | A choice the specification leaves open, or a declared deviation | a check that pins the choice, and the reason written in the row |

**What "100%" means.** Every row below has a check that passes. A row that is `todo` or `open` is not covered, and
the claim is not made while one is left. A check is only worth what it catches: the math suite is mutation-tested
(23 single-formula breaks of `bsdf_math`, every one detected) and so is the composed BSDF (`compose`: 28 breaks of
`bsdf.h.slang`, every one detected; `sample`: 20 breaks of the sampler, the densities and the MIS code, every one detected
but an equivalent one, a different flip rule of the sheen's v-cavity that gives the same half-vector distribution). The rows to come must be too.

**Status.** `covered` passes today against the code in `shaders/bsdf/`. `todo` has no check yet.
`open` is a question or a probable deviation that needs a decision or a fix first.

Suites: `python tests/bsdf/run_tests.py [table|math|compose|couple|sample]`. Check names below: `math:GGX`,
`math:G2`, ... are the sections of `bsdf_math_test.slang`; `compose: <preset>` is a preset of `bsdf_compose_test.slang`,
the whole BSDF against the whole specification oracle `spec_oracle.h.slang`; `sample: N` are the sections of
`bsdf_sample_test.slang`; `table` is `bsdf_table_test.slang`, the GGX table that nvpro_core2 bakes against the exact
albedo. See the [README](README.md).

## Core: metallic-roughness (Appendix B, Materials chapter)

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| CORE-1 | N | `material = mix(dielectric_brdf, metal_brdf, metallic)` | compose: dielectric, metallic 0.5 | covered |
| CORE-2 | N | `metal_brdf = conductor_fresnel(f0 = baseColor, specular_brdf(α = roughness²))` | compose: metal | covered |
| CORE-3 | N | `dielectric_brdf = fresnel_mix(ior 1.5, base = diffuse_brdf(baseColor), layer = specular_brdf(α))`, F0 of a non-metal is 0.04 | compose: dielectric; math:FRESNEL (F0(1.5) = 0.04) | covered |
| CORE-4 | I | GGX `D`, height-correlated `G`, visibility `V = G / (4 abs(N.L) abs(N.V))`, `specular_brdf = V D` | math:GGX, math:G2 (vs the printed formulas) | covered |
| CORE-5 | I | Lambert `1/π · color` | compose: dielectric | covered |
| CORE-6 | I | Schlick `F = f0 + (1 - f0)(1 - abs(V.H))^5`, `fresnel_mix` `f0 = ((1-ior)/(1+ior))²` | math:FRESNEL; compose: dielectric | covered |
| CORE-7 | I | The visible-normal sampler draws the density `D_V` it reports; `D` integrates to 1 | math:GGX | covered |
| CORE-8 | N | A physically accurate BRDF MUST be positive, reciprocal, energy conserving | energy: sample: 3 (metal furnace), 4 (a clear dielectric boundary: reflection plus transmission is 1, entering glass, leaving it past the critical angle, into water, between two media of the same index) | open: positivity and full-BRDF reciprocity unchecked; view-dependent specular multiple-scattering compensation, coat Fresnel and sheen scaling limit reciprocity. CORE-16 checks the diffuse lobe alone |
| CORE-9 | I | α = 0 cannot be evaluated: clamp α or take a mirror path | math: `ggxD` at and near the mirror at alpha 1e-6; every roughness becomes an alpha through `kMinRoughness` (metallic-roughness, specular-glossiness, `makeMaterial`), and sample: 8 case 13 (a mirror made with roughness 0 is not absorbed); the coat's value, density and MIS weight in the mirror direction; 16 sampled coat directions are not absorbed (mutation: the printed form is detected) | covered. The host floors the roughness (0.001 for the coat, 0.0014 for the base) and the evaluation is finite down to it. The coat's D is evaluated in the stable form `sin² + cos² a²` with sin² = `\|h x n\|²`: on the cosine, `a² / (π (N.H² (a² - 1) + 1)²)` is infinite in float at N.H == 1 (`a² - 1` rounds to -1), which gave NaN weights and absorbed every mirror reflection of a smooth coat |
| CORE-10 | C | The BRDF is 0 for N.L ≤ 0 (reflection lobes); the specification only has Heaviside factors on H.L, H.V | compose (random pairs on both sides of the surface) | covered |
| CORE-11 | N | base color = factor × texture × `COLOR_0`; sRGB decode; metallic from B, roughness from G, linear; factors multiply textures; missing texture = 1 | none | todo (material preparation) |
| CORE-12 | N | normal = normalize((rgb·2 - 1) ⊙ (scale, scale, 1)) | none | todo |
| CORE-13 | N | emissive = factor × sRGB-decoded texture, alpha ignored | none | todo |
| CORE-14 | N | `strength`-scaled occlusion `1 + strength (o - 1)`; a path tracer SHOULD ignore it | none | todo (rasterizer applies it, path tracer ignores it) |
| CORE-15 | I | The frame the BSDF works in is orthonormal and right-handed, and the coat normal in it is a unit vector, whatever tangent the mesh gives (a tangent not perpendicular to the normal, from interpolation or a non-uniform scale, must not change the lobes) | math: `setFrame` with a tangent at T.N 0.6 (mutation: the raw tangent is detected) | covered. A tangent with T.N from 0.3 to 0.7 gave a coat normal of length 1.05 to 1.25, past the pole of D, and next-event samples above 1000 |
| CORE-16 | C | The dielectric's diffuse is coupled to its specular using Kulla and Conty (2017), `(1 - E(V)) (1 - E(L)) / (1 - Eavg)`, E the albedo of the specular with its Fresnel and multiple scattering. The diffuse lobe is reciprocal and its albedo is what the specular leaves. This does not establish reciprocity of the full BRDF: the specular's multiple-scattering compensation is view-dependent. The specification's `fresnel_mix` weights the diffuse by `1 - F(V.H)` per light direction instead; at roughness 0.05 and a view 3 degrees above the surface the two lobes reflect 1.72 times what arrives. Where there is no table (the caustic photons, the core-only path) or a thin film, `fresnel_mix` | couple: the albedo of the diffuse equals `1 - E` (F0 0.04, 0.3 and 1, 5 roughnesses, 4 views), the furnace is 1, diffuse-lobe reciprocity 1e-7, the fits of the average albedo of the GGX lobe within 1e-2; sample 6: the rasterizer's diffuse matches the integral of the coupled lobe (0.001) | covered. The average of the multiple-scattering factor is taken at the average S, the one approximation (furnace 1 within 5e-4 in the test). Two table reads per diffuse evaluation |

## KHR_materials_ior

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| IOR-1 | N | Default 1.5; `dielectric_brdf` uses `fresnel_mix(ior)` | compose: ior 1.8 | covered |
| IOR-2 | I | `dielectric_f0 = ((ior-1)/(ior+1))²` | math:FRESNEL | covered |
| IOR-3 | N | `ior = 0`: the Fresnel term MUST be 1 for every view and light direction | math:FRESNEL (Schlick with F0 = dielectricF0(0); the exact Fresnel is undefined at a ratio of 0 and is not used there); compose: ior 0 | covered |
| IOR-4 | N | `ior = 0`: all features treat the index as infinite; dispersion has no effect | math:SMALL | covered (spread); todo (refraction with ior 0) |
| IOR-5 | N | `ior` affects the transmission strength through the Fresnel term, and refraction with volume | compose: volume 1 -> 1.5, glass into water, thin transmission ior 2.4; sample: btdf lobes | covered |

## KHR_materials_specular

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| SPC-1 | N | `fresnel_mix`: layer weighted `weight · fresnel`, base weighted `1 - weight · max_value(fresnel)` | compose: ior 1.8, specular color | covered |
| SPC-2 | I | `f0 = min(F0(ior) · specularColor, 1) · specular`, `f90 = specular` | compose: ior 1.8, specular color | covered |
| SPC-3 | N | `specularColor` may exceed 1; the product with F0 is clamped to 1 before multiplying by `specular` | compose: specular color above 1 | covered |
| SPC-4 | N | With `KHR_materials_ior`, 0.04 becomes `((ior - outside)/(ior + outside))²` | compose: ior 1.8 | covered |
| SPC-5 | N | With volume, specular does not change the refraction direction; in total internal reflection `F90` is NOT scaled by `specular` | compose: leaving glass, specular 0.6; sample: leaving glass, specular 0 (the tilted microfacets reach total internal reflection while F at H = N is 0: the sampler must still draw that reflection) | covered |
| SPC-6 | N | specular = factor × texture.a; color = factor × sRGB texture.rgb | none | todo |

## KHR_materials_clearcoat

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| CC-1 | N | `coated = fresnel_coat(Nc, ior 1.5, weight = clearcoat, base = material, layer = specular_brdf(Nc, α = clearcoatRoughness²))`; zero factor disables | compose: clearcoat presets | covered |
| CC-2 | I | `clearcoat_fresnel = 0.04 + 0.96 (1 - abs(V.Nc))^5`; the coat BRDF takes all dot products with `Nc` | compose: clearcoat presets | covered |
| CC-3 | N | The coat's index is independent of the base `ior` (always 1.5) | compose: clearcoat over ior 1.8 | covered |
| CC-4 | N | Without `clearcoatNormalTexture` no normal mapping is applied to the coat, even if the base is normal mapped | none (rendered by hand on the Khronos sample assets ClearCoatCarPaint and ClearcoatWicker: only the coat's highlights change, no NaN) | fixed: `evaluateMaterial` takes `Nc = state.N` (the interpolated vertex normal) and builds the coat map on `(state.T, state.B, state.N)`, as the base's does; todo: an automated check (the `Nc` debug view of a base-mapped, coated asset against the vertex normal) |
| CC-5 | I | Emission is darkened by the coat's Fresnel share | [clearcoat_emission](../render/emissive_texture.py) checks normal and oblique emission against Schlick on both tracing paths | `coated_photons` checks the change in lighting through a clear pane. |
| CC-6 | N | clearcoat = factor × tex.r, roughness = factor × tex.g | none | todo |
| CC-7 | N | Clearcoat layered under nothing but sits on top of sheen | compose: all layers | covered |

## KHR_materials_sheen

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| SH-1 | I | Charlie `D = (2 + 1/α_g) sin^(1/α_g) θ_h / 2π`, `α_g = sheenRoughness²` | math:CHARLIE (vs the extension's GLSL) | covered |
| SH-2 | I | Charlie visibility `V = 1 / ((1 + λ(N.V) + λ(N.L)) 4 N.V N.L)` and the fitted `l(x)` | math:CHARLIE | covered |
| SH-3 | N | The sheen layer is over the MR material; the base is scaled by the sheen albedo scaling; `sheen_material = sheenColor · sheen_brdf + material · scaling` | compose: sheen, all layers | covered |
| SH-4 | C | The scaling uses `1 - max3(sheenColor) E(V.N)` (the extension's "trade a bit of accuracy" form), not `min(E(V.N), E(L.N))` | compose: sheen, all layers | covered; the check pins the V-only form |
| SH-5 | N | The sheen is under the clearcoat | compose: all layers | covered |
| SH-6 | N | sheenColor = factor × sRGB texture.rgb, sheenRoughness = factor × texture.a; zero color disables | none | todo |
| SH-7 | C | The sheen visibility is not clamped to 1 (the extension's text); the Khronos Sample Renderer clamps it, which only differs where N.V and N.L are both about 0.1 or less | compose (the oracle has no clamp) | covered |

## KHR_materials_transmission

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| TR-1 | N | `dielectric_brdf = fresnel_mix(1.5, base = mix(diffuse_brdf(baseColor), specular_btdf(α) · baseColor, transmission), layer = specular_brdf(α))` | compose: thin-walled, volume, glass into water, leaving glass | covered |
| TR-2 | I | Thin-walled BTDF: `V_T D_T` with `H_T = normalize(V - 2 (N.L) N + L)`, `G_T` separable Smith | math:REFRACT (H_T); compose: thin-walled | covered |
| TR-3 | C | The BTDF uses the separable Smith masking the extensions print (the height-correlated form is the other common choice) | compose: every transmission preset | covered |
| TR-4 | N | Metals absorb the refracted light: with `metallic = 1` the transmission factor has no effect | compose: metal + transmission | covered |
| TR-5 | N | Transmission modifies the base layer only; the specular reflection is unchanged | compose: transmission + diffuse trans., coat + sheen over transmission | covered |
| TR-6 | C | The Fresnel weight of the transmitting lobes is taken at `N.V` (the specification does not say; the Sample Renderer does the same) | compose (the oracle takes the Fresnel of a transmitting lobe at N.V) | covered |
| TR-7 | N | Transmitted light is tinted by `baseColor` | compose: thin-walled, volume presets | covered |
| TR-8 | N | transmission = factor × texture.r | none | todo |

## KHR_materials_volume

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| VOL-1 | N | `thickness = 0` is thin-walled; larger is a volume boundary; a ray tracer uses the traced distance, not the texture | none | todo |
| VOL-2 | N | `σ_t = -log(c)/d`, `T(x) = e^(-σ_t x) = c^(x/d)`; `attenuationDistance` defaults to +∞, color to 1 | math:SMALL (formula, infinity) | covered (function); todo (path tracer integration) |
| VOL-3 | I | `H_TR = -normalize(η_i V + η_o L)` and the refractive BTDF `\|H.L\|\|H.V\| / (\|N.L\|\|N.V\|) · η_o² G D / (η_i H.V + η_o H.L)²` | math:REFRACT; compose: volume 1 -> 1.5, glass into water, leaving glass | covered |
| VOL-4 | I | Fresnel of a boundary seen from its denser side: Schlick at the angle on the less dense side, and 1 at total internal reflection | compose: leaving glass, glass into water | covered; follows the extension's cases, not the exact Fresnel |
| VOL-5 | N | The refraction direction depends on `KHR_materials_ior` only | compose: volume presets; sample: btdf lobes (the refracted direction and its density) | covered |
| VOL-6 | N | attenuationColor, attenuationDistance, thickness are not textured except `thicknessTexture` (raster) | none | todo |
| VOL-7 | I | A boundary between two media of the same index (`ior` 1.0 in air, or the index of the medium around the object) does not bend the ray: the transmission is a delta straight through. The refraction half vector `eta_V V + eta_L L` is 0 there | sample: 4 (the albedo of a same-index boundary is 1), 5 (the delta takes the share `1 - F(N.V)`, carries the tint, goes in the direction `-V`); the density of the lobe is 0 and the sample's is `kDirac` | covered. The `ior 1.0` row of the Khronos IOR test grid rendered black while the refracted sample's density was 0 / 0 and the sampler absorbed it: the delta is marked explicitly |
| VOL-8 | C | At an exact match to air, `isIndexMatchedVolume` removes dielectric reflection on surface and shadow paths for fully transmissive, nonmetallic volumes without clearcoat or iridescence | [volume_transmittance.py](../render/volume_transmittance.py) compares a light just inside and outside a fog box on both backends | Integration coverage of the fog case. The test does not isolate the two Fresnel terms. |

## KHR_materials_diffuse_transmission

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| DT-1 | N | `base = mix(diffuse_brdf(baseColor), diffuse_btdf(diffuseTransmissionColor), diffuseTransmission)` inside `fresnel_mix` | compose: diffuse transmission | covered |
| DT-2 | I | `diffuse_btdf = 1/π · color` when V and L are on opposite hemispheres, else 0 | compose: diffuse transmission | covered |
| DT-3 | N | The specular reflection and the Fresnel weighting are unchanged | compose: diffuse transmission | covered |
| DT-4 | N | With `KHR_materials_transmission`, the transmission overrides: `mix(diffuse_bsdf, specular_btdf · baseColor, transmission)` | compose: transmission + diffuse trans. | covered |
| DT-5 | N | diffuseTransmission = factor × texture.a; color = factor × sRGB texture.rgb | none | todo |

## KHR_materials_anisotropy

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| AN-1 | N | `α_t = mix(α, 1, strength²)`, `α_b = α` | math:ANISO | covered |
| AN-2 | N | The distribution `1 / (π α_t α_b ((h.t)²/α_t² + (h.b)²/α_b² + (h.n)²)²)` | math:ANISO (vs `D_GGX_anisotropic`), math:GGX (normalization) | covered |
| AN-3 | I | `V_GGX_anisotropic` | math:ANISO | covered |
| AN-4 | N | Direction = `(tex.rg · 2 - 1)` rotated by `anisotropyRotation`, strength = factor × tex.b, default texel (1, 0.5, 1) | manual: render `AnisotropyRotationTest` (the rotated meshes must look like the unrotated ones); no automated check | todo |
| AN-5 | N | The lobes of the base specular and the metal use the anisotropic distribution | compose: anisotropy, aniso + retro + iridescence | covered |

## KHR_materials_iridescence

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| IRI-1 | N | Metal: `mix(conductor_fresnel(f0, spec), spec · iridescent_fresnel(1, filmIor, baseColor, thickness), iridescence)` | compose: iridescence, aniso + retro + iridescence | covered |
| IRI-2 | N | Dielectric: `mix(fresnel_mix(...), rgb_mix(base, spec, iridescent_f), iridescence)`, `rgb_mix` weights the base by `1 - max(rgb)`; with specular: `mix(specular_weight · fr, iridescent_f, iridescence)` | compose: iridescence, iridescence + specular + coat | covered |
| IRI-3 | I | `iridescent_fresnel`: the Belcour-Barla thin film with Schlick at both interfaces and the analytic spectral integration | math:THINFILM (vs the extension's GLSL) | covered |
| IRI-4 | N | thickness = `mix(min, max, tex.g)` (min may exceed max); defaults ior 1.3, 100 to 400 nm; iridescence = factor × tex.r | none | todo |
| IRI-5 | I | The reflectance of the reference algorithm can exceed 1 (1.23 on the suite's grid): the composition clamps it to 1 [C], so `1 - max3(F)` stays >= 0 | compose: film reflectance above 1 | covered |
| IRI-6 | C | The thin film follows the extension's GLSL (Belcour-Barla, the model of the Sample Renderer's `iridescence.glsl`), not the MDL thin-film model | none | covered by IRI-3 |
| IRI-7 | N | A clearcoat over iridescence adds no interface | compose: iridescence + specular + coat | covered |
| IRI-8 | C | The film is evaluated at the view angle N.V, once per hit, not per direction at V.H: the extension says only "the viewing angle", and the Khronos Sample Renderer's `pbr.frag` calls `evalIridescence` with `NdotV` once per fragment, for the dielectric (F0 with `specular`) and for the metal (the base color), and reuses it for every light and the image-based lighting. | compose: the oracle takes N.V (mutation: a wrong film angle is detected, for the dielectric and for the metal) | covered |

## KHR_materials_dispersion

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| DSP-1 | N | `dispersion = 20 / V_d`; 0 means none | math:SMALL | covered |
| DSP-2 | I | `n_F - n_C = (n_d - 1)/V_d`; channels `(ior - h, ior, ior + h)`, `h = (ior - 1) · 0.025 · dispersion`; red clamped to ≥ 1 | math:SMALL | covered |
| DSP-3 | C | The path tracer samples one wavelength per path instead of three channels | none | todo: pin that the model reduces to DSP-2 at the red, green, blue wavelengths |
| DSP-4 | C | Every follower of a path through glass takes the wavelength itself: the BSDF does not choose one, so a caller that does not (the photon tracer once) refracts at the index of the material and its caustic is white | math: `needsWavelength`, `takeWavelength` (the rule); the callers (path tracer, photon tracer) by a render only | covered (the rule); todo: an automated render of a dispersive ball's caustic (by hand: saturation 0.85 with the rule, 0.13 without) |

## KHR_materials_retroreflection

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| RR-1 | N | `mix(brdf, brdf_retro, w)` for the metal and the dielectric BRDF, `w` = factor × texture.r, before the metallic mix | compose: retroreflection presets; sample: 2 (branch mixture histogram) | covered |
| RR-2 | I | MRM: `V_retro = reflect(-V, N)` replaces `V` for H, Fresnel, sampling and pdf; not for BTDFs, clearcoat, sheen | math:SMALL; compose: retroreflection, coat + sheen over transmission | covered |
| RR-3 | N | Applied after anisotropy, iridescence and specular replaced the BRDFs | compose: aniso + retro + iridescence | covered |

## Emission

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| EM-1 | N | `KHR_materials_emissive_strength`: emissive = factor × texture × `emissiveStrength` | none | todo (the host folds the strength into the factor) |

## The rasterizer: the lobes under closed-form light

The rasterizer cannot sum over the directions of the environment, so it lights the same six lobes with the split sum of the
environment (`bsdf::ambient`, [bsdf_ambient.h.slang](../../shaders/bsdf/bsdf_ambient.h.slang)) and, for the punctual lights, with
`bsdf::evaluateReflection` and `bsdf::lobeValue` themselves. The specification binds none of this (it describes the material, not an
integrator), so every row is a choice **[C]**. The checks are in the `sample` suite: section 6 integrates the lobes over the sphere
in a white furnace with the albedos of the tables exact (by quadrature) and compares with `ambient`; section 7 gives each lobe an
environment that answers with the direction it was asked about, and compares what comes back with the specification's own recipe.

| ID | Lvl | Requirement | Check | Status |
|---|---|---|---|---|
| RAS-1 | C | The rasterizer's material is the lobes of `shaders/bsdf`, not a second model: no nvpro_core2 BSDF evaluator, `PbrMaterial` or `pbr_*` header is included | `gltf_raster.slang` includes `bsdf/` and no `nvshaders/bsdf_*` or `nvshaders/pbr_*`; the shader builds in CMake | covered |
| AMB-1 | C | The light of an environment is the split sum: each lobe's directional albedo (the table) times the environment blurred to the lobe's width; exact for a uniform environment | sample: 6 (the albedos of the tables exact by quadrature) | covered |
| AMB-2 | C | These weights are the integral of the lobe, not an approximation: the coat, the sheen, both specular BRDFs (Schlick through `F0 (E - B) + F90 B`, the film, the multiple scattering, the retroreflection) and the diffuse transmission | sample: 6 (a metal, a coat, a glass, a material without specular: 2e-3, the quadrature's own error; the diffuse transmission: 2e-3), 7 (a sheen over a coated metal, a thin-film glass); mutation: 16 single-formula breaks of `bsdf_ambient.h.slang`, every one detected | covered |
| AMB-3 | C | The diffuse reflection keeps what the dielectric specular's albedo leaves, `1 - max3(Rd)`: the integral of the lobe coupled to the specular (CORE-16). Under a thin film the lobe is `fresnel_mix`, `1 - F(V.H)` per direction (the Sample Renderer's `mix(diffuse, specular, F)` does the same), and the closed form keeps `1 - max3(Rd)`, which is the approximation | sample: 6, exact to 1e-3 for a dielectric, deviation at most 0.06 under a thin film, bound 0.09 | covered |
| AMB-4 | C | The specular transmission passes its share `wT E`: the albedo of the GGX lobe stands for the BTDF's own, which differs by the separable masking; what is behind comes from the caller (the screen) | sample: 6, deviation at most 0.053 (a glass of index 2.4), bound 0.06 | covered |
| AMB-5 | C | Where each lobe looks the environment up: the specular along the mirror of V about N (anisotropy bends N as the Sample Renderer's `ibl.glsl` does, retroreflection blends in the view itself), the coat about its normal, the diffuse along N, the diffuse transmission along -N, the sheen in the cosine-blurred environment along the mirror (there is no Charlie-prefiltered cube) | sample: 7 (all but the sheen's blur, which is the stand-in and is not measured) | covered, the sheen's blur is a stand-in |
| AMB-6 | C | A view behind the plane of the coat normal does not see the coat: the lobe has no value there, though the table holds E at \|V.Nc\| | sample: 6 (coat, Nc tilted), 7 (the fourth view) | covered |
| RAS-2 | C | The surface is a thin wall: the lobes are the thin-walled ones, `thickness` only sets the slab. What passes through is the screen behind the surface (`getIBLVolumeRefraction`), the specular transmission of a punctual light sees the light shifted by the transmission ray (the diffuse transmission does not), and both lose what Beer's law takes over the slab | by hand: `scenes/make_glass_scene.py`, backdrop 0.5, against the path tracer: clear glass 0.488 (0.489), tinted 0.416 0.426 0.053 (0.417 0.427 0.052), half transmissive 0.400 (0.390); a rough glass is brighter, 0.385 against 0.308, the screen sample only blurs | todo (no automated image test) |
| RAS-3 | C | A transmissive fragment is not drawn by the opaque pass, where there is no capture yet (the double-sided opaque bucket draws it there as well as the blend bucket): drawn, it would be captured and seen through itself | the same scene: with the fragment drawn the clear glass reads 0.248 | todo (same) |
| RAS-4 | C | Emission is scaled by `1 - kc`, the coat's share (the Sample Renderer's `1 - clearcoat F`); the occlusion factor applies to the indirect light only | none | todo |

## Not specification clauses: integrator invariants

The estimator is only as right as these, and they are checked with the specification rows.

| ID | Requirement | Check | Status |
|---|---|---|---|
| INV-1 | `Σ w_l g_l` equals the target (identity 3.1) | compose | covered |
| INV-2 | The pdf reported by evaluation is the density the sampler draws from; its integral is the share of non-absorbed samples (I4) | sample: 1 (per lobe), 2 (mixture) | covered |
| INV-3 | The sampled albedo equals the integrated albedo | sample: 1, 2 | covered |
| INV-4 | White furnace: with no absorption, albedo 1 | math:SMALL (`E · M(f0 = 1) = 1`); sample: 3 | covered |
| INV-5 | The GGX table equals the exact albedo | table | covered |
| INV-6 | The light-side weights of `evaluateMis` plus the BSDF-side weights of the samples add up to the BSDF, lobe by lobe and branch by branch (the balance heuristic partitions unity) | sample: 2 | covered |
| INV-7 | A material whose every lobe is a near mirror (`bsdf::isMirror`: alpha below `kMirrorAlpha`, 1e-3, no diffuse, no sheen, a coat that is a mirror too) gets no next-event estimation for an area light or the environment, and its BSDF sample takes the whole weight (the density `kDirac`): exactly unbiased, one technique with weight 1. A point light keeps its light sample: no BSDF ray can hit it. | sample: 8 (the truth table on 13 materials; the light side of the MIS adds 1e-7 of the albedo to a mirror at the host's roughness floor and 1.5e-3 at the threshold, bound 5e-3); mutation: 9 single breaks of `isMirror`, every one detected | covered |

## Coverage

A row is covered only when nothing in its Status cell says `todo` or `open`. Rows that are `todo` have no check yet and are not claimed.

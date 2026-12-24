# The Khronos PBR material: the math of `evaluateMis` and `sample`

This document explains the two calls through which the path tracer uses the glTF PBR material:

- `bsdf::evaluateMis`: how much of a **light sample** the surface sends to the camera, already weighted for multiple importance sampling (MIS);
- `bsdf::sample`: the **next direction** of the path, with its weight, its density and its kind.

For every formula you can see the math, where it comes from (the specification or a paper, with a link), how we applied it, and the function that computes it. It is the companion of [the path tracer walkthrough](pathtracer_walkthrough.md), which follows the shader `gltf_pathtrace.slang` and treats the material as these two calls. The code is in [`shaders/bsdf/`](../shaders/bsdf/).

**The code is always right.** This text names functions and files and never copies code, so it cannot drift away from it. If the text disagrees with the code, the text is wrong. The details that are not about these two calls (mirror-only materials, the volume transport, the path estimator, the thin-film model, the rasterizer, the tests, the reference algorithm) are in [`khronos_pbr_appendices.md`](khronos_pbr_appendices.md).

## How to read it

**If you only want the two calls:** read [3.1](#31-in-short) and [3.2](#32-a-guided-tour-a-red-plastic), then 3.3 to 3.8. Skip sections 1.2, 1.3, 4 and 5 and 3.9 until you need them.

| Part | What it gives you |
|---|---|
| [1. The model on one page](#1-the-model-on-one-page) | The six lobes, the layers, the specification's names and ours. |
| [2. The core](#2-the-core-the-ingredients-of-a-lobe) | Fresnel, GGX and the two core lobes: the value and the density of a lobe. |
| [3. The two calls](#3-the-two-calls-evaluatemis-and-sample) | **The heart.** A summary, a guided tour with numbers, then the math of `makeView`, `evaluateMis` and `sample`. |
| [4. The extensions](#4-the-extensions-what-each-one-adds) | What each `KHR_materials_*` extension changes in a lobe. Skip on a first reading. |
| [5. Beyond the specification](#5-beyond-the-specification-what-we-add) | Multiple scattering, the diffuse coupling, numerical guards. Optional. |
| [Code map](#code-map), [References](#references) | Where each piece lives; every specification clause and paper. |

### Conventions

- **Directions** point away from the surface. `V` goes to the camera (or the previous path vertex), `L` to the light (or the next vertex), `N` is the shading normal, `H` the half vector `normalize(V + L)`. The lobe functions of `shaders/bsdf/` work in the local frame `(T, B, N)`, where `N` is `z`; the entry points (`makeView`, `evaluateMis`, `sample`) take and return world vectors.
- **Cosine-weighted values.** The BSDF code never returns the bare BSDF `f`. It returns $\hat f(V,L) = f(V,L)\,|N\cdot L|$, the integrand of the rendering equation without the incoming radiance. Every "value" below includes the cosine.
- **RGB.** Bold symbols are RGB triples; products are per channel. $\max_3(\mathbf c)$ is the largest channel (`max3`). $\mathbf L_e$ is the radiance a light emits toward the surface; $\mathbb E[\cdot]$ is an expected value.
- **Tags.** **[Spec]** a text of the glTF specification or of a ratified extension (with a link); **[Paper]** a published method (with a link); **[Ours]** our choice, where the specification leaves room; **[Draft]** an extension that Khronos has not ratified (a draft pull request or a Release Candidate).
- **Each block** has the math with its source, then **In the code.** with the functions and files ([`bsdf.h.slang`](../shaders/bsdf/bsdf.h.slang), [`bsdf_core.h.slang`](../shaders/bsdf/bsdf_core.h.slang), [`bsdf_sample.h.slang`](../shaders/bsdf/bsdf_sample.h.slang), [`bsdf_math.h.slang`](../shaders/bsdf/bsdf_math.h.slang)).

### The symbols

One letter, one meaning, across the whole guide.

| Symbol | Meaning | In the code |
|---|---|---|
| $v$ | **value** of a lobe at $L$ (cosine included) | `lobeValue` |
| $p$ | **density** of that lobe's own sampler at $L$, per solid angle | `lobeValue` (`pdf`) |
| $s$ | **selection**: the chance `sample` picks the lobe | `lobeSelection` |
| $p_{light}$ | density of the **light** sample | `lightPdf` |
| $w_{light}$, $w_{bsdf}$ | the two **MIS weights** of a direction; they add up to 1 | `misWeight` |
| $r_\bullet$ | a **share** used to build the selections (a chance, not a density) | `makeView` |
| $m$, $t$, $d$ | metallic, transmission, diffuse transmission | `Material` |
| $\mathbf F_d$, $\mathbf F_m$ | Fresnel of the dielectric, of the metal | `dielectricFresnel`, `metalFresnel` |
| $k_c$, $k_s$ | layer factor: light taken by the coat, by the sheen | `View::kc`; `View::sheenScale` $=1-k_s$ |
| $k_{base}$ | what is left for the base layers, $(1-k_c)(1-k_s)$ | `View::base` |
| $k_T$ | what the transmitting lobes keep, $1-\max_3\mathbf F_d(N\cdot V)$ | `View::wT` |
| $K$ | what the dielectric specular leaves for the diffuse | `diffuseCoupling` |
| $M$, $E$ | multiple-scattering factor; directional albedo | `multiScatter` |
| $D$, $G_1$, $G_2$, $\mathbf F$ | GGX distribution, masking, masking-shadowing, Fresnel | `bsdf_math.h.slang` |

Each section may add a few local symbols; they are defined where they are used.

---

## 1. The model on one page

### 1.1 The six lobes

The material is a sum of up to six small pieces, called **lobes**. Each lobe has a value $v$ (how much light it sends from `L` to `V`, cosine included) and its own sampler with a density $p$ (how likely that sampler is to draw `L`). A lobe is the part of the formula that has one sampling density.

| Lobe | What it is | Layer | Sampler |
|---|---|---|---|
| `coat` | the clearcoat's GGX reflection | `KHR_materials_clearcoat` | GGX visible normals, around the coat normal |
| `sheen` | the Charlie sheen | `KHR_materials_sheen` | Charlie half vector, v-cavity |
| `ggx` | the base specular reflection, dielectric and metal | core | GGX visible normals |
| `diffuse` | the Lambert diffuse reflection | core | cosine hemisphere |
| `btdf` | the specular transmission | `KHR_materials_transmission` (`_volume`) | GGX visible normals, refracted |
| `dt` | the diffuse transmission | `KHR_materials_diffuse_transmission` | cosine hemisphere, far side |

With the core alone, only `ggx` and `diffuse` exist.

**In the code.** The `kLobe*` constants and `lobeValue` (`bsdf.h.slang`); `lobeValue` returns each lobe's value and the density of its own sampler.

### 1.2 The layered model

*Reference: skip on a first reading.* The specification summarises the metallic-roughness material in one figure, "BRDFs and Mixing Operators"
([Complete Model](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#complete-model)). Here is the same graph with the extensions added
(cyan). Each box carries the specification's name and the function that computes it. Read it from the top; the last mix is the coated material.

```mermaid
flowchart TB
  classDef core fill:#f3f4f6,stroke:#6b7280,color:#1f2937
  classDef ext fill:#ecfeff,stroke:#0891b2,color:#1f2937
  classDef mix fill:#fef3c7,stroke:#d97706,color:#1f2937

  diff["diffuse_brdf<br/>diffuseValue"]:::core
  dbtdf["diffuse_btdf<br/>dtValue"]:::ext
  sbtdf["specular_btdf<br/>btdfValue"]:::ext
  spec["specular_brdf<br/>reflectiveTerms, ggxValue"]:::core

  mixdt["mix by diffuseTransmission<br/>the dt lobe"]:::mix
  mixt["mix by transmission<br/>the btdf lobe"]:::mix
  fm["fresnel_mix with F_d<br/>dielectricFresnel"]:::mix
  cf["conductor_fresnel with F_m<br/>metalFresnel"]:::mix

  dielectric["dielectric_brdf"]:::core
  metal["metal_brdf"]:::core
  material["material = mix by metallic<br/>the ggx and diffuse lobes of lobeValue"]:::mix

  sheenb["sheen_brdf<br/>sheenValue"]:::ext
  sheenm["sheen_material<br/>albedo scaling, makeView"]:::mix
  coatb["clearcoat_brdf<br/>coatTerms"]:::ext
  coated["coated_material = mix by clearcoat times F_c<br/>coatShare"]:::mix

  diff --> mixdt
  dbtdf --> mixdt
  mixdt --> mixt
  sbtdf --> mixt
  mixt --> fm
  spec --> fm
  fm --> dielectric
  spec --> cf
  cf --> metal
  dielectric --> material
  metal --> material
  material --> sheenm
  sheenb --> sheenm
  sheenm --> coated
  coatb --> coated

  ior["ior, specular<br/>f0, f90 of F_d"]:::ext -.-> fm
  irid["iridescence<br/>thin film in F"]:::ext -.-> fm
  irid -.-> cf
  aniso["anisotropy<br/>alpha pair"]:::ext -.-> spec
  vol["volume, dispersion<br/>refraction, index"]:::ext -.-> sbtdf
  retro["retroreflection<br/>V becomes V_r"]:::ext -.-> dielectric
  retro -.-> metal
  vol -.-> fm
  scat["scatter<br/>thin-walled rewrite"]:::ext -.-> mixt
```

Grey boxes are the core, cyan ones are extensions, amber ones are mixing operators. Dotted arrows are extensions that change a box without adding one.
The renderer does not run this graph box by box. It expands it into the six lobes of 1.1; section 3.4 gives the expansion.
The retroreflection arrows reach only the ggx and diffuse lobes in the code, since the extension does not touch the BTDFs.

**In the code.** `lobeValue` (`bsdf.h.slang`) evaluates one lobe; `evaluateReflection` adds the four that reflect and `evaluate` adds the two that transmit.

### 1.3 The specification's names and ours

*Reference.* The names are those of [Appendix B](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation) and of the extensions' READMEs.

| Specification | Our function (file) | Where we differ |
|---|---|---|
| `diffuse_brdf(color)` | `diffuseValue` (`bsdf.h.slang`) | cosine and base weight included; the coupling replaces $1-\max_3 F$ (5.2) |
| `specular_brdf(α)` | `reflectiveTerms`, `ggxValue` (`bsdf.h.slang`); `ggxD`, `ggxSmithT`, `ggxG2` (`bsdf_math.h.slang`) | height-correlated $G$ of `main` (2.3); multiple scattering (5.1) |
| `conductor_fresnel(f0, bsdf)` | `metalFresnel` (`bsdf.h.slang`), `schlick` (`bsdf_math.h.slang`) | none |
| `fresnel_mix(ior, base, layer)` | `dielectricFresnel`; base weight in `diffuseValue` | coupling with tables, $1-\max_3 F$ without |
| `metal_brdf`, `dielectric_brdf`, `material` | `ggx` and `diffuse` lobes, summed by `evaluateReflection` (`bsdf.h.slang`) | expanded by lobe (3.4) |
| `mix(a, b, t)` | the weights $(1-m)$, $m$, $t$, $d$ inside each lobe value | none |
| `fresnel_coat`, `clearcoat_brdf`, `coated_material` | `coatShare`, `coatTerms` (`bsdf.h.slang`) | multiple scattering on the coat |
| `sheen_brdf`, `sheen_material` | `sheenValue`, `sheenPdf`, `makeView` (`bsdf.h.slang`); `charlieD`, `charlieVisibility` (`bsdf_math.h.slang`) | scaling uses $E(V)$ only (the extension's simplified form) |
| `specular_btdf(α)` | `btdfTerms`, `btdfValue` (`bsdf.h.slang`) | weighted by $k_T$ (4.5) |
| `diffuse_btdf(color)` | `dtValue` (`bsdf.h.slang`) | none |
| `iridescent_fresnel`, `rgb_mix` | `iridescentFresnel` (`bsdf_thin_film.h.slang`); `filmOverDielectric`, `filmOverMetal` (`bsdf.h.slang`) | film evaluated at $N\cdot V$ once per hit |
| anisotropic `D_GGX`, `V_GGX` | `ggxD`, `ggxSmithT`, `ggxG2`, `anisotropicAlpha` (`bsdf_math.h.slang`) | no visibility clamp (4.8) |
| `V_retro`, `*_brdf_retro` | `retroreflectedView` (`bsdf_math.h.slang`), `evaluateReflection` | none |
| index at a wavelength | `dispersedIor` (`bsdf_dispersion.h.slang`) | wavelength sampling per path is ours |
| `scatter_bsdf`, phase function | scatter block of `evaluateMaterial` (`gltf_material_eval.h.slang`); `henyeyGreenstein` (`bsdf_volume.h.slang`) | a draft extension |

**In the code.** Each row names its functions and files.

---

## 2. The core: the ingredients of a lobe

The base material, and the parts every lobe is built from. The code is in [`bsdf_math.h.slang`](../shaders/bsdf/bsdf_math.h.slang) (building blocks), [`bsdf_core.h.slang`](../shaders/bsdf/bsdf_core.h.slang) (the core alone) and [`bsdf.h.slang`](../shaders/bsdf/bsdf.h.slang) (the full material).

### 2.1 Inputs and the frame

The shader turns glTF parameters and textures into a color, a metallic value and a roughness, and does all its math in a frame aligned with the normal.

**[Spec]** [Metallic-Roughness Material](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#metallic-roughness-material) and
[Microfacet Surfaces](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#microfacet-surfaces):

$$
\mathbf c = \mathbf c_{factor}\,\mathbf c_{tex}\,\mathbf c_{vertex},\qquad
m = \operatorname{clamp}(m_{factor}\,\mathrm{tex}_{metal},\,0,\,1),\qquad
r = \max(r_{factor}\,\mathrm{tex}_{rough},\;r_{min}),\qquad
\alpha = r^2 ,
$$

where $\mathrm{tex}_{rough}$ and $\mathrm{tex}_{metal}$ are the green and blue channels of the metallic-roughness texel. **[Ours]** $r_{min}$ is `kMinRoughness`: GGX has no value at $\alpha = 0$, so a perfect mirror would be NaN.
The code keeps $\alpha$ as a pair $(\alpha_x,\alpha_y)$ (equal here; anisotropy, section 4.8, separates them).

**[Paper]** All dot products are taken in an orthonormal, right-handed frame around the shading normal
(Duff et al., [Building an Orthonormal Basis, Revisited](https://jcgt.org/published/0006/01/01/)). $N\cdot V$ is `V.z`.
**[Ours]** A normal map can tilt the shading normal so that $V$ falls below the horizon. The view is then bent up until its cosine is `kMinViewCos`, as glTF viewers do, so the texel does not go black.

**In the code.** `makeMaterial` (`bsdf.h.slang`) builds a bare material; with textures, `evaluateMaterial` calls `prepareMaterialCore` (`gltf_material_eval.h.slang`).
`makeFrame` (`bsdf_math.h.slang`) builds the frame, `setFrame` (`bsdf.h.slang`) stores it, and `Frame::toLocal` converts a vector. `makeView` (`bsdf.h.slang`) converts the view and applies the bend
(`coreView` in `bsdf_core.h.slang` for the core alone); the entry points convert the light once.

### 2.2 Fresnel

Fresnel says how much light a surface reflects at a given angle: little when you look straight at it, more at grazing angles.

**[Spec]** [Fresnel](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#fresnel) (Schlick's approximation):

$$
F(\mathbf f_0, f_{90}, x) = \mathbf f_0 + (f_{90} - \mathbf f_0)\,(1 - x)^5, \qquad x = |V\cdot H| .
$$

- **Dielectric** (plastic, paint, glass): $\mathbf F_d = F(\mathbf f_0, f_{90}, x)$ with $f_{90} = 1$ and $\mathbf f_0 = F_0(\eta) = \big(\tfrac{\eta-1}{\eta+1}\big)^2$.
  The core index $\eta = 1.5$ gives `kCoreF0`.
- **Metal**: $\mathbf F_m = F(\mathbf c, 1, x)$, with the base color as $\mathbf f_0$.

**[Ours]** $\mathbf f_0$ and $f_{90}$ are material fields, because `KHR_materials_ior` and `KHR_materials_specular` change them (4.1, 4.2); they default to the core's values.

**In the code.** `schlick` (it calls `schlickWeight`, $(1-x)^5$) and `dielectricF0` are in `bsdf_math.h.slang`. `dielectricFresnel` and `metalFresnel` (`bsdf.h.slang`) call `schlick`
with `Material::f0`, `Material::f90` and `core.baseColor`; their `film` argument is the thin film of 4.9.
`coreLobes` (`bsdf_core.h.slang`) uses `kCoreF0` directly.

### 2.3 The specular BRDF: D, G and the visibility

$D$ says how many tiny mirror facets point along $H$; $G$ says how many of those the light and the camera can both see; the factor 4 is the change of variables from half vectors to directions (one cosine cancels, leaving $4V_z$ below).

**[Spec]** [B.3.2 Specular BRDF](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#specular-brdf), with $D$ after [Walter et al. 2007](https://www.cs.cornell.edu/~srm/publications/EGSR07-btdf.pdf):

$$
f_s = \frac{G\,D}{4\,|N\cdot L|\,|N\cdot V|} ,\qquad
D = \frac{\alpha^2}{\pi\,\big((N\cdot H)^2(\alpha^2 - 1) + 1\big)^2}.
$$

**[Ours]** For $G$ the code uses the height-correlated Smith form ([Heitz 2014](https://jcgt.org/published/0003/02/03/)). Its masking term is

$$
T(\mathbf k) = \sqrt{1 + \alpha^2\,(1 - k_z^2)/k_z^2}, \qquad
G_1(\mathbf k) = \frac{2}{T(\mathbf k) + 1}, \qquad G_2(V, L) = \frac{2}{T(V) + T(L)} .
$$

With the cosine of the rendering equation included, the value of the specular BRDF is

$$
\hat f_s = \frac{D\,G_2}{4\,V_z} = \frac{D}{2\,V_z\,(T_V + T_L)} .
$$

$G_2/(4|N\cdot V||N\cdot L|)$ is the visibility $\nu$ of the specification; the separable product $G_1(V)G_1(L)$ is not used.

**In the code.** In `bsdf_math.h.slang`: `ggxD`,
`ggxSmithT` ($T$), `ggxG1`, `ggxG2`, `ggxVisibility` ($\nu$; the coat uses it).
`reflectiveTerms` (`bsdf.h.slang`) computes $\hat f_s$ as field `ggx` straight from two `ggxSmithT` values and does not call `ggxG2`; `coreLobes` (`bsdf_core.h.slang`) does the same for the core.

*Note.* The published 2.0.1 page prints a separable $G$; the `main` branch of the [specification](https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/Specification.adoc) (since 2026-01-25) prints the height-correlated one, which we follow. For two roughnesses (anisotropy), the code evaluates $D(\mathbf h) = \chi^+(h_z)\,/\,\big(\pi\alpha_x\alpha_y(h_x^2/\alpha_x^2 + h_y^2/\alpha_y^2 + h_z^2)^2\big)$ and $T = \sqrt{1 + (\alpha_x^2k_x^2 + \alpha_y^2k_y^2)/k_z^2}$, equal to the formulas above when $\alpha_x=\alpha_y$. The specification's Heaviside factors $\chi^+$ are dropped for $G$ (the lobe is zero unless $L$ is above the surface, and $H\cdot V > 0$ for a reflection) and kept for $D$ (zero for $h_z \le 0$).

### 2.4 The two core lobes

The dielectric is a specular layer over a diffuse base: the base receives what the specular did not reflect. The metal has only the specular. The code splits this sum into two lobes, `ggx` and `diffuse`, each with a value and a density. **These are the $v$ and $p$ that section 3 uses.**

**[Spec]** [Metal BRDF and Dielectric BRDF](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#metal-brdf-and-dielectric-brdf):

$$
\begin{aligned}
\text{metal\_brdf} &= \mathbf F_m\,f_s, \\
\text{dielectric\_brdf} &= \mathbf F_d\,f_s + (1 - \max_3\mathbf F_d)\,\frac{\mathbf c}{\pi}, \\
\text{material} &= (1 - m)\,\text{dielectric\_brdf} + m\;\text{metal\_brdf}.
\end{aligned}
$$

Taking the **largest** channel is the rule of
[`KHR_materials_specular`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_specular/README.md#extending-materials);
for the core, $\mathbf F_d$ is gray, so it is the plain $F_d$. See also [`fresnel_mix`](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#complete-model).

**[Ours]** One value and one density per lobe. The values include the cosine:

$$
\begin{aligned}
v_{ggx} &= \big[(1-m)\,\mathbf F_d + m\,\mathbf F_m\big]\;\frac{D\,G_2}{4\,V_z}, &
p_{ggx} &= \frac{D\,G_1(V)}{4\,V_z},\\[2pt]
v_{diffuse} &= (1-m)\,(1 - \max_3\mathbf F_d)\;\mathbf c\;\frac{L_z}{\pi}, &
p_{diffuse} &= \frac{L_z}{\pi}.
\end{aligned}
$$

**[Paper]** $p_{ggx}$ is the density of the visible-normal sampler of section 3.7. It draws a mirror normal $\mathbf h$ among those the view can see, with density
$D_V(\mathbf h) = G_1(V)\max(0,V\cdot\mathbf h)\,D(\mathbf h)/V_z$ ([Heitz 2018](https://jcgt.org/published/0007/04/01/)), and reflects $V$ about it; changing variables from $\mathbf h$ to $L$ divides by $4\,V\cdot\mathbf h$.
The cosine-weighted hemisphere has density $L_z/\pi$. Each $v$ has no selection probability in it: section 3.3 divides by $p$ and by $s$.

In the full material, the ggx value is also multiplied by the layer factor $k_{base}$ (1 for the core) and by the multiple-scattering factor of section 5.1; the diffuse value is multiplied by $k_{base}$, by $K$ (what the specular leaves, section 5.2, in place of $1-\max_3\mathbf F_d$) and by $(1-t)(1-d)$. Section 3.4 lists all six values.

**In the code.** `coreLobes` (`bsdf_core.h.slang`) returns both values and $p_{ggx}$ in one call; `evaluateCore` returns their sum.
In the full material, `ggxValue` and `diffuseValue` (`bsdf.h.slang`) are $v_{ggx}$ and $v_{diffuse}$, fed by `reflectiveTerms` (field `ggx` is $D G_2/(4V_z)$, field `pdf` is $p_{ggx}$, field `Fd` is $\mathbf F_d$);
`lobeValue` returns the value and the density of one lobe, chosen by its `lobe` argument (`kLobeGgx`, `kLobeDiffuse`, ...); in the `kLobeDiffuse` case $p_{diffuse}$ is written as `L.z * kInvPi`. `diffuseCoupling` supplies $K$.

---

## 3. The two calls: `evaluateMis` and `sample`

### 3.1 In short

The material is a sum of up to six small **lobes** (section 1.1). At a direction $L$, each lobe knows two numbers: its **value** $v$ (the light it passes toward the camera, cosine included) and its **density** $p$ (how likely the lobe's own sampler is to produce $L$). A third number, the **selection** $s$, says how likely `sample` is to pick that lobe.

- **`evaluateMis`** (light side). A light sample has already chosen $L$, with density $p_{light}$. For each lobe we take $v$ and multiply it by $w_{light}=p_{light}/(p_{light}+p)$: how much to trust the light sample rather than a BSDF sample, for this lobe. `value` is the sum.
- **`sample`** (next ray). Pick **one** lobe at random (odds $s$), draw $L$ from that lobe's sampler, and return it. `weight` $=v/(s\,p)$ corrects for looking at one lobe only and for drawing $L$ unevenly. `pdf` $=p$ tells the next hit how likely this ray was, so it can compute the matching MIS weight.

The one subtle point: the two `pdf` fields are different numbers, on purpose (section 3.8).

| Field | Meaning | In words | Who reads it |
|---|---|---|---|
| `MisResult.value` | the light sample's contribution, **cosine and MIS weight inside** | $\sum_{lobes} v\,w_{light}$ | the path tracer multiplies it by throughput $\times\,\mathbf L_e/p_{light}$ and adds it, times the shadow ray's visibility |
| `MisResult.pdf` | density of the whole *mixture* of lobes at $L$ | $\sum_{lobes} s\,p$ | only a test: 0 means the surface cannot send light toward $L$, so the shadow ray is skipped |
| `SampleResult.L` | the new direction, world space | drawn from the picked lobe's sampler | the next ray |
| `SampleResult.weight` | importance-sampling weight | $v/(s\,p)$ | throughput $\mathrel{*}=$ `weight` |
| `SampleResult.pdf` | density of the lobe that was drawn | $p$ (no $s$) | kept as `lastSamplePdf` (`kDirac` instead for a mirror-only material, section 3.8); the next hit builds its MIS weight from it |
| `SampleResult.event` | the kind of bounce | diffuse or glossy, reflection or transmission; `kEventNone` = absorbed | the path tracer: ends the path if none; flips inside/outside on a transmission through a volume boundary (thickness above 0); keeps a newly chosen dispersion wavelength on a glossy transmission; marks the first-ray glossy reflection for the DLSS specular hit distance |

```mermaid
flowchart LR
  light["light sample<br/>L, p_light"] --> eval["evaluateMis"]
  eval -- value --> rad["radiance += throughput x Le / p_light x value"]
  eval -- pdf --> test{"pdf > 0 ?"}
  test -- no --> skip["skip the shadow ray"]
  dice["dice xi"] --> samp["sample"]
  samp -- L --> ray["next ray"]
  samp -- weight --> thr["throughput *= weight"]
  samp -- pdf --> last["lastSamplePdf"]
  last --> nexthit["next hit: MIS weight"]
  samp -- event --> logic["path logic"]
```

Why not one `pdf`? Because the two MIS weights of a lobe must add up to 1 (section 3.8).

Files: [`bsdf_sample.h.slang`](../shaders/bsdf/bsdf_sample.h.slang) (the two calls), [`bsdf.h.slang`](../shaders/bsdf/bsdf.h.slang) (lobes, `View`), [`bsdf_core.h.slang`](../shaders/bsdf/bsdf_core.h.slang) (`MisResult`, `SampleResult`, `misWeight`). The path tracer's side is in [walkthrough chapters 12 and 13](pathtracer_walkthrough.md#12-evaluation-bsdfevaluatemis).

### 3.2 A guided tour: a red plastic

Numbers first, ideas after. A red plastic: base color $\mathbf c=(0.8,0.2,0.2)$, $m=0$, roughness 0.5 so $\alpha=0.25$. View and light are 53.13° from the normal, on opposite sides, so $H=N$ and $N\cdot V=N\cdot L=0.6$. The light sample has $p_{light}=1$ (a made-up number, as in the walkthrough). Only two lobes exist, the specular (ggx) and the diffuse.

This is the core-only build (`evaluateMisCore`, `sampleCore`; the lobes are `coreLobes`). The full `evaluateMis` and `sample` have the same structure, but the diffuse value carries the coupling $K$ of section 5.2 and the specular the multiple-scattering factor of section 5.1, so their numbers differ slightly.

**Step 1. The three numbers of each lobe** (the formulas are in section 2.4).

| | specular (ggx) | diffuse |
|---|---|---|
| $F_d(V\cdot H)=0.04+0.96\,(1-0.6)^5$ | 0.0498 | |
| $D(H)=1/(\pi\alpha^2)$ | 5.093 | |
| $T(V)=T(L)=\sqrt{1+\alpha^2\tan^2\theta}$ (Smith's $T=1+2\Lambda$) | 1.0541 | |
| $G_2 = 2/(T_V+T_L)$, $G_1(V)=2/(1+T_V)$ | 0.9487, 0.9737 | |
| value $v$ | $F\,D\,G_2/(4\,N\cdot V)=0.1003$ (white) | $(1-F)\,\mathbf c\,0.6/\pi=(0.1452,0.0363,0.0363)$ |
| density $p$ | $D\,G_1(V)/(4\,N\cdot V)=2.066$ | $0.6/\pi=0.1910$ |
| selection $s$ | $F(N\cdot V)=0.0498$, an estimate of the light the specular reflects (`coreSpecularShare`; here $H=N$, so it equals $F_d(V\cdot H)$) | $1-F=0.9502$ |

**Step 2. `evaluateMis`.**
- $w_{light}$: specular $1/(1+2.066)=0.326$, diffuse $1/(1+0.191)=0.840$.
- `value` $=0.1003\cdot0.326+(0.1452,0.0363,0.0363)\cdot0.840=(0.155,\,0.063,\,0.063)$.
- `pdf` $=0.0498\cdot2.066+0.9502\cdot0.1910=0.284$.

The narrow specular lobe has a large $p$, so the light sample keeps only a third of its credit. The wide diffuse lobe has a small $p$, so the light sample keeps most of it. The rest goes to the bounce rays.

**Step 3. `sample`**, if the dice pick this $L$. $\xi_3$ is compared with the shares: below 0.0498 the specular lobe is picked (say $\xi_3=0.03$), otherwise the diffuse one.
- Diffuse (probability 0.9502): `weight` $=v/(s\,p)=(0.8,0.2,0.2)$, the base color (the cosine, $\pi$ and the share $1-F$ all cancel, and so do the Fresnel factors, because $H=N$ here). `pdf` $=0.191$. `event` is `kEventDiffuseReflection`.
- Specular (probability 0.0498): `weight` $=0.1003/(0.0498\cdot2.066)=0.974=G_2/G_1(V)$. `pdf` $=2.066$. `event` is `kEventGlossyReflection`.

The next hit would read `pdf` 0.191 or 2.066, not the mixture 0.284.

**Two variants.**
- *A point light* (a delta, $p_{light}=$ `kDirac`): $w_{light}=1$ for every lobe, so `value` is the plain sum $(0.245,0.137,0.137)$. `pdf` is unchanged.
- *A gold metal* ($m=1$, $\mathbf c=(1,0.77,0.3)$, same geometry): the whole share is specular, $s=1$, and $F_m=\operatorname{schlick}(\mathbf c)=(1,0.772,0.307)$ is colored. `weight` $=\mathbf F_m\,G_2/G_1(V)=(0.974,0.753,0.299)$.

The same plastic is drawn in [walkthrough 12.1](pathtracer_walkthrough.md#121-a-worked-example-the-core-material) and [13.6](pathtracer_walkthrough.md#136-a-worked-example-the-core-material).

### 3.3 The estimator and MIS

The light that a surface sends toward the camera from a light source (with $\mathbf L_e$ the radiance the light emits toward the surface) is the integral

$$
\int \hat f(V,L)\,\mathbf L_e(L)\,d\omega ,\qquad \hat f = f\,|N\cdot L| \quad(\text{the value of section 2, cosine included}).
$$

There are two ways to find the light, and each estimates this integral:

- **Light sampling** (next-event estimation): the light picks $L$ with density $p_{light}$. Estimate: $\hat f\,\mathbf L_e/p_{light}$.
- **BSDF sampling**: `sample` picks $L$ with density $p$. If the new ray hits an emitter, estimate: $\hat f\,\mathbf L_e/p$.

Each is bad where the other is good: a mirror finds a small light only by BSDF sampling, and a rough surface under a small light only by light sampling. **Multiple importance sampling** (MIS) gives each estimate a weight, and the two weights of one direction add up to 1. We use the **balance heuristic** ([Veach and Guibas 1995](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Veach95.pdf)): a technique's weight is its density over the sum of both,

$$
w_{light} = \frac{p_{light}}{p_{light} + p},\qquad w_{bsdf} = \frac{p}{p_{light} + p},\qquad w_{light} + w_{bsdf} = 1 .
$$

**[Ours]** The density $p$ in the weights is not the whole material's. The material is a sum of lobes, $\hat f=\sum_l v_l$, so we treat each lobe as its own problem with its own pair of techniques, and use **that lobe's density**. Section 3.8 shows that the weights still add up. `evaluateMis` applies the light side; the path tracer applies the BSDF side at the next hit, from `SampleResult.pdf`.

**Why lobes.** A sum of lobes could be sampled as a mixture (section 3.8 gives its density), but this renderer draws one lobe per bounce, so that MIS can weigh each lobe against the light with that lobe's own closed-form density. That is the design: one density per lobe, one lobe per bounce. The six lobes are in section 1.1; their values are in sections 2.4, 4.3 to 4.7 and the table of 3.4.

Every value also holds *layer factors* (section 3.4) that only scale it. With retroreflection ([section 4.11](#411-khr_materials_retroreflection)) the ggx and diffuse lobes are evaluated twice, once for the view $V$ and once for the reflected view, and each evaluation is its own technique; everything below holds for each of them.

### 3.4 `makeView`: what depends on the view only

Once per hit, `makeView(material, V, albedos)` does three things: it fixes the view, it works out how much light each top layer takes and hands the rest down (the **layer factors**), and it decides the **selection** $s$ of every lobe. The selections only change the noise, not the average: any positive shares that add up to 1 give the same result ([Veach and Guibas 1995](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Veach95.pdf), one-sample estimator).

**The layer factors.** Think of a stack. Light arrives at the coat: the fraction $k_c$ is reflected there and $1-k_c$ goes down. The sheen takes its share $k_s$ of what is left. What remains, $k_{base}$, reaches the base (the dielectric and the metal). The transmitting lobes only get what the dielectric's specular did not reflect, $k_T$. Example: a full coat ($q_c=1$) seen head-on has $k_c=0.04$, so $k_{base}=0.96$ and the red plastic of 3.2 keeps 96% of its value.

- $k_c = q_c\,F(0.04, 1, |V\cdot N_c|)$, the coat's share (`coatShare`, `View::kc`); $q_c$ is the clearcoat weight (section 4.3).
- $k_s = \max_3(\mathbf c_{sh})\,E_{sh}(V)$, the sheen's share.
- $k_{base}=(1-k_c)(1-k_s)$, what is left for the base layers (`View::base`).
- $k_T = 1-\max_3\mathbf F_d(N\cdot V)$, what the transmitting lobes keep (`View::wT`).

The view itself is bent up to a small minimum $V_z$ (`kMinViewCos`), so that a normal-mapped silhouette does not turn black.

**The selections.** `sample` must pick a lobe before it knows $L$, so it bets on how much light each lobe reflects, from the top layer down: the coat gets its share, the sheen a share of what is left, the base gets the rest, and inside the base the specular gets about its Fresnel reflectance and the diffuse what the specular leaves. A floor keeps a lobe that can reflect from being impossible, and a cap keeps some chance for the lobes below. With $r_{spec}=\operatorname{clamp}\big(\tfrac13\sum_{ch}\mathbf F_{d,ch}(N\cdot V),\,r_{floor},\,s_{max}\big)$ the dielectric's specular share ($r_{floor}=s_{min}$ if the dielectric can reflect, else 0; $s_{min}$ is `kMinSpecularShare`, $s_{max}$ a cap just below 1 in `makeView`), $r_{base}=(1-k_c)\big(1-\operatorname{clamp}(k_s,0,s_{max})\big)$ and $r_{refr}=r_{base}(1-m)(1-r_{spec})$:

| Lobe | Selection $s$ |
|---|---|
| coat | $k_c$ |
| sheen | $(1-k_c)\operatorname{clamp}(k_s,0,s_{max})$ |
| ggx | $r_{base}\,[\,m + (1-m)\,r_{spec}\,]$ |
| btdf | $r_{refr}\,t$ |
| dt | $r_{refr}\,(1-t)\,d$ |
| diffuse | the rest, $1-(\text{the other five})$ |

**[Ours]** These are *estimates*: the true Fresnel $\mathbf F_d(V\cdot H)$ depends on $L$, which is not known when the lobe is picked, so $r_{spec}$ uses the Fresnel at $H=N$. The core material alone uses the same rule with two lobes (`coreSpecularShare`).

**The six values** (reference). Each value is its lobe's formula times the layer factors above it. $\hat f_s$ is the specular term of section 2.3, $K$ what the dielectric specular leaves for the diffuse (section 5.2).

| Lobe | Value $v$ (cosine included) | Function |
|---|---|---|
| coat | $k_c\,\hat f_s(\alpha_c;N_c)$ | `coatTerms` |
| sheen | $(1-k_c)\,\mathbf c_{sh}\,D_{ch}\,Vis_{sh}\,(N\cdot L)$ | `sheenValue` |
| ggx | $k_{base}\,\big[(1-m)\mathbf F_d + m\mathbf F_m\big]\,\hat f_s$ | `ggxValue` |
| diffuse | $k_{base}\,(1-m)\,K\,(1-t)(1-d)\,\mathbf c\,(N\cdot L)/\pi$ | `diffuseValue` |
| btdf | $k_{base}\,(1-m)\,k_T\,t\,\mathbf c\,\hat f_{btdf}$ | `btdfValue` |
| dt | $k_{base}\,(1-m)\,k_T\,(1-t)\,d\,\mathbf c_{dt}\,(-N\cdot L)/\pi$ | `dtValue` |

$\mathbf c$ is the base color, except that the btdf uses `transmissionColor` and the diffuse `diffuseColor`, which equal it unless dispersion or `KHR_materials_scatter` tint them. The multiple-scattering factor of section 5.1 also multiplies $\mathbf F_d$ and $\mathbf F_m$ in ggx and $\hat f_s$ in coat. The sum of the six is the layered formula of section 1.2, expanded: nothing is counted twice, and the dielectric's and the metal's specular are one lobe because they share a sampler. A lobe the material does not have, or whose side $L$ is not on, has $v=0$ and $p=0$.

**In the code.** `makeView` → `View` (`selCoat`, `selSheen`, `selGgx`, `selBtdf`, `selDt`), `lobeSelection(view, lobe)` (it returns the diffuse share as the remainder, so the six always add up to 1), `lobeValue(m, v, lobe, ...)` for one lobe's $v$ and $p$ (`bsdf.h.slang`).

### 3.5 `evaluateMis`

**Input.** A light direction $L$ (world space) and its density $p_{light}$ (`lightPdf`, from `sampleLights`, section 3.9). A delta light, such as a point light, has no density: it is marked `kDirac`.

**One lobe.** The lobe adds its value times the light's MIS weight, $v\,\dfrac{p_{light}}{p_{light}+p}$, and its share of the mixture density, $s\,p$. **All lobes:**

$$
\texttt{value} = \sum_{lobes} v\,\frac{p_{light}}{p_{light} + p},\qquad
\texttt{pdf} = \sum_{lobes} s\,p .
$$

A lobe with $p=0$ at $L$ (wrong side, extension off) adds nothing. For a delta light the weight is 1. $V_z\le0$ returns zeros; `makeView` has already bent $V$ up. The fields and who reads them are in the table of section 3.1.

**Where each piece comes from.** The weight is the balance heuristic of section 3.3, against **that lobe's own density**, not against the mixture. That is our choice, and section 3.8 shows why it is correct.

**In the code.** `evaluateMis` (`bsdf_sample.h.slang`) is a short list of `addLobe` calls: coat, sheen, btdf, dt, then ggx and diffuse (sharing one `reflectiveTerms`: half vector, Fresnel, density; with retroreflection, once per branch). `misWeight` and the value-taking `addLobe` are in `bsdf_core.h.slang`; the lobe-index `addLobe` is in `bsdf_sample.h.slang`. Coat, sheen, btdf and dt take their value and density from `lobeValue`; ggx and diffuse from `ggxValue`, `diffuseValue` and `reflectiveTerms` (the same functions `lobeValue` calls). The core-only build has `evaluateMisCore`, with the same two lines for its two lobes.

### 3.6 `sample`

**Input.** Three uniform random numbers $\xi=(\xi_1,\xi_2,\xi_3)$: $\xi_3$ picks the lobe, $(\xi_1,\xi_2)$ shape the direction.

**Steps.**
1. **Pick a lobe** with probability $s$. `pickLobe` lays the lobes end to end on $[0,1)$ in the order coat, sheen, ggx, btdf, dt, each on an interval as wide as its share, the diffuse taking the rest. $\xi_3$ lands in one interval and is rescaled to a fresh uniform number, reused for the later choices (the sheen's flip, the retroreflection branch).
2. **Draw a direction** from that lobe's own sampler (section 3.7).
3. **Evaluate the same lobe** at that direction: $v$ and $p$, with the same functions `evaluate` sums.

(With retroreflection there is one more step between 1 and 2: the branch, $V$ or the reflected view, section 4.11.)

**What it returns** (the table of section 3.1 says who reads each field).
- `L`: the drawn direction, in world space.
- `weight` $=\dfrac{v}{s\,p}$. The standard one-sample estimator: pick one term of a sum with probability $s$ and divide by it ([Veach and Guibas 1995](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Veach95.pdf); [PBRT, section 13.10](https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/Importance_Sampling)).
- `pdf` $=p$: the lobe's **own** density, without $s$ (with retroreflection, times the probability of the branch drawn: each branch is its own technique, section 4.11).
- `event`: `kEventDiffuseReflection` (diffuse), `kEventDiffuseTransmission` (dt), `kEventGlossyTransmission` (btdf) or `kEventGlossyReflection` (the others). The default, `kEventNone`, is an absorbed sample.

**What cancels in the weight** (single scattering). The layer factors are inside $v$, the shares in $s$, and the sampler's density in $p$, so most of the formula cancels:

| Lobe | $v/(s\,p)$ becomes | In words |
|---|---|---|
| diffuse (core) | $\dfrac{1-F_d(V\cdot H)}{1-F_d(N\cdot V)}\,\mathbf c$ | the cosine and $\pi$ cancel; the Fresnel factors cancel only where $V\cdot H = N\cdot V$, as in the worked example of section 3.2 ($H=N$), where the weight is the base color (the share is $1-F_d(N\cdot V)$, before its floor and cap) |
| ggx, metal | $\mathbf F_m\,G_2/G_1(V)$ | the colored Fresnel, about the base color at normal incidence |
| ggx, dielectric | $\dfrac{\mathbf F_d}{r_{spec}}\,\dfrac{G_2}{G_1(V)}$ | turns the *estimated* Fresnel share into the *true* one; near 1 close to the mirror direction, where $H\approx N$, for a gray Fresnel |
| coat | $G_2/G_1(V)$ | at most 1 |

$G_2/G_1(V)$ is at most 1, and close to 1 except at grazing angles on rough surfaces. The layer factors and $r_{base}$ cancel (the coat's $1-k_c$ too), up to the sheen's clamp. The other lobes follow the same pattern: $v$ over $s\,p$.

**Absorbed samples** (`absorbed()`: `event = kEventNone`, weight 0). `sample` returns one if $V_z\le0$; the picked lobe has selection 0; the direction is on the wrong side (a reflection below the surface, total internal reflection); or the density is 0 or the weight is not finite.

**The delta.** The only delta in the BSDF is the straight transmission of a boundary whose two indices are equal (`isIndexMatched`). Its direction is $-V$, its weight is `btdfStraightWeight` divided by $s_{btdf}$, and its `pdf` is `kDirac`.

**In the code.** `sample` → `sampleLobe` (`bsdf_sample.h.slang`); `pickLobe`; `lobeValue`, `lobeSelection` (`bsdf.h.slang`). The core-only build has `sampleCore` (`bsdf_core.h.slang`), with steps 1 to 3 for two lobes (no retroreflection branch).

### 3.7 The samplers

Each lobe draws $L$ from its own distribution. The Fresnel, the multiple scattering and the layer factors are not in the sampler: they are in $v$, so the weight carries them.

| Lobe | Draw | Density $p(L)$ | Source |
|---|---|---|---|
| diffuse, dt | cosine-weighted hemisphere: $r=\sqrt{\xi_1}$, $\varphi=2\pi\xi_2$, $L=(r\cos\varphi, r\sin\varphi, \sqrt{1-\xi_1})$; dt mirrors $L_z$ | $\lvert N\cdot L\rvert/\pi$ | **[Paper]** Malley's method, [PBRT 13.6.3](https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/2D_Sampling_with_Multidimensional_Transformations) |
| ggx, coat | a visible normal $\mathbf h$, then $L=\operatorname{reflect}(-V,\mathbf h)$ | $\dfrac{D\,G_1(V)}{4\,N\cdot V}$ | **[Paper]** Heitz, [JCGT 7(4), 2018](https://jcgt.org/published/0007/04/01/); the Jacobian $1/(4\,V\cdot H)$ is from Walter et al., [EGSR 2007](https://www.cs.cornell.edu/~srm/publications/EGSR07-btdf.pdf) |
| btdf, volume | the same visible normal, then `refractThrough` | below | **[Paper]** Walter et al. 2007 (the refraction Jacobian) |
| btdf, thin-walled | reflect $V$ about $\mathbf h$, mirror $L_z$ | the reflection's, with $H$ the thin-walled half vector | **[Ours]** after the transmission extension |
| sheen | a Charlie half vector by inversion, then $\mathbf h$ or its mirror image | below | **[Ours]**, on the Charlie $D_{ch}$ of Estevez and Kulla, [2017](https://fpsunflower.github.io/ckulla/data/s2017_pbs_imageworks_sheen.pdf) |

The **volume btdf** density, with $x_V=V\cdot H$, $x_L=-L\cdot H$ and $\Delta=\eta_1x_V-\eta_2x_L$ ($\eta_1$ on the side of $V$, $\eta_2$ on the side of $L$):

$$
p(L)=\frac{\eta_2^2\,D\,G_1(V)\,x_V\,x_L}{N\cdot V\;\Delta^2}.
$$

The **sheen** draws $\varphi=2\pi\xi_1$ and $\sin\theta_h=(1-\xi_2)^{1/(1/\alpha_g+2)}$, then picks $\mathbf h$ or its mirror image about $N$ in proportion to the cosine each leaves with $V$ (a "v-cavity" choice). Its density is

$$
p(L)=\frac{D_{ch}(H)\,H_z}{2\max(V\cdot H,\,2H_zV_z)}.
$$

Notes:
- The visible-normal density in $\mathbf h$ is $D_V(\mathbf h)=G_1(V)\max(0,V\cdot\mathbf h)\,D(\mathbf h)/N\cdot V$. Sampling the normals the view can *see*, not all of them, is what keeps the weight $G_2/G_1(V)$ near 1.
- The coat samples in a frame around its own normal $N_c$, isotropic, with the view mirrored about the coat plane when it lies beyond it.
- The btdf does not choose between reflection and refraction with a Fresnel: the dielectric's reflection is the ggx lobe's, so every visible normal refracts, and a microfacet past the critical angle is absorbed. It samples with the isotropic $\alpha_b$, also for an anisotropic base.
- The sheen has no published sampler; the test suite compares its histogram with the density.

**In the code.** `sampleCosineHemisphere`, `ggxSampleVndf`, `refractThrough`, `charlieSampleH` (`bsdf_math.h.slang`; `ggxVndfPdf` is the density of the visible normal $\mathbf h$, and times $1/(4\,V\cdot H)$ it is the lobes' inline $D\,G_1(V)/(4V_z)$ in $L$; the tests use it); the lobe's own terms in `reflectiveTerms`, `btdfTerms`, `coatTerms`, `sheenPdf` (`bsdf.h.slang`); the cases of `sampleLobe`.

### 3.8 Why the two halves add up, and why two different pdfs

**In plain words.** Each lobe is a small two-technique problem: a light sample and the lobe's own sampler. For the estimate to be unbiased, the two weights of that problem must add up to 1. That works only if **both sides use the same density for the lobe**: $p$ against $p_{light}$ on one side, and the same $p$ against the same $p_{light}$ on the other.

A check with the numbers of section 3.2, for the diffuse lobe and $p_{light}=1$. The light side gives 0.840. The BSDF side, with the lobe's density 0.191, gives $0.191/(0.191+1)=0.160$: the sum is 1. If `sample` reported the mixture density 0.284 instead, the BSDF side would give $0.284/1.284=0.221$, and the sum would be 1.06: too bright.

**The proof.** Split the direct-light integral by lobe: $\sum_{lobes}\int v\,\mathbf L_e\,d\omega$. Each term has two techniques, with densities $p_{light}$ and $p$.

- **Light side** (`evaluateMis`): $\mathbb E_{light}=\sum_{lobes}\int v\,\mathbf L_e\,\dfrac{p_{light}}{p_{light}+p}\,d\omega$.
- **BSDF side** (`sample`, then the emitter hit): the lobe is drawn with probability $s$, the direction with density $p$, the weight is $v/(s\,p)$, and the caller multiplies by $p/(p+p_{light})$. So
$$
\mathbb E_{bsdf}=\sum_{lobes}s\int p\,\frac{v}{s\,p}\,\mathbf L_e\,\frac{p}{p+p_{light}}\,d\omega=\sum_{lobes}\int v\,\mathbf L_e\,\frac{p}{p+p_{light}}\,d\omega .
$$

The weights of each term add up to 1, so $\mathbb E_{light}+\mathbb E_{bsdf}=\int\hat f\,\mathbf L_e\,d\omega$: the estimator is unbiased. The proof needs two things: both sides use the same density for the same technique, and every lobe is picked with a positive selection wherever its value is not zero (this is what the floor $s_{min}$ in `makeView` is for).

**So the two `pdf` fields are different numbers.**

| | `MisResult.pdf` | `SampleResult.pdf` |
|---|---|---|
| Density of | the mixture $\sum s\,p$ | one lobe, $p$ |
| Contains the selection $s$ | yes | **no** |
| Used for | "can the BSDF reach this light?" | the BSDF-side MIS weight at the next hit |

`MisResult.pdf` is the mixture because the reachability test must say yes if *any* lobe can produce $L$; a single lobe's density would miss the others. The usual balance heuristic on the actual sampling frequency would include $s$ ([PBRT, section 13.10.1](https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/Importance_Sampling)). Both choices are unbiased when the two weights of a term form a partition of unity, and the code's choice does. Replacing one side only by the mixture breaks it, as the check above shows.

**Delta cases.** After a delta event (a camera ray, a mirror bounce, an index-matched transmission) `lastSamplePdf` is `kDirac` and the BSDF-side weight is 1: next-event estimation cannot reach a delta lobe, so nothing is counted twice. For a mirror-only material (`isMirror`) the path tracer takes no light sample from an area light or the environment and gives the BSDF sample the whole weight; the rule is in [walkthrough 10.3](pathtracer_walkthrough.md#103-is-it-worth-asking-nexteventvalid).

**In the code.** The light side is `addLobe` and `misWeight`; the BSDF side is `SampleResult.pdf` stored as `lastSamplePdf` and used by `computeEnvHitMisWeight`, `computeEmitterHitMisWeight` and `computeSkySunHitMisWeight` (`pathtrace_functions.h.slang`; [walkthrough 7.2](pathtracer_walkthrough.md#72-the-same-light-found-two-ways)). The sampler tests check the pairing lobe by lobe (`tests/bsdf`).

### 3.9 Where $p_{light}$ comes from

`lightPdf` is the density, per solid angle, of the light sample `sampleLights` drew (`DirectLight.pdf`). It is a product of probabilities: the technique (`lightWeight` or `envWeight`, $\tfrac12$ each; a technique that does not exist hands its share to the others), then for the lights the category (`punctualWeight` or `emissiveWeight`, $\tfrac12$ each), then the choice of the light inside the category, and finally the solid-angle density of the point. Below, $P_{tech}$ is the product of the first two factors that apply. The radiance the path receives is $\mathbf L_e/p_{light}$ with the same product, so a rarely chosen technique is weighted up. At the next hit the BSDF-side weight rebuilds the same density from local data, which is why the two must agree.

- **Punctual lights** are deltas: $p_{light}=$ `kDirac`, light-side weight 1. The sky's sun is the exception: a BSDF ray can land on its disk, so it has a density, $P_{lights}\,P_{punctual}\,(1/n_{punctual})/\Omega_{sun}$ (`skySunNeePdf`).
- **Emissive triangles** are chosen by power with a Vose alias table ([Vose 1991](https://doi.org/10.1109/32.92917)), and the point is uniform on the triangle ([PBRT 14.2.2](https://pbr-book.org/3ed-2018/Light_Transport_I_Surface_Reflection/Sampling_Light_Sources)). The area cancels: $p_{light}=P_{tech}\,\tilde L_i\,r^2/(W\,|\cos\theta_\ell|)$, with $r$ the distance to the sampled point, $\tilde L_i$ the emitter's *defensive luminance* and $W$ the sum over all emissive triangles of area times defensive luminance (`emissiveTotalWeight`; `sampleEmissiveTriangle`, `emitterHitSolidAnglePdf`).
- **The environment** is one lat-long image sampled with an alias table ([Binder and Keller 2019](https://arxiv.org/abs/1901.05423)); its density is stored in the image's alpha channel (`sampleEnvironment`).

The walkthrough follows it in [chapter 10](pathtracer_walkthrough.md#10-choosing-a-light-samplelights) and [7.2](pathtracer_walkthrough.md#72-the-same-light-found-two-ways).

---

## 4. The extensions: what each one adds

You can skip this section on a first reading: the two calls of section 3 do not depend on it. Each extension changes the value $v$, the density $p$ or the share $s$ of one lobe.

The value $v$ includes the cosine. The sampler of every lobe is in [3.7](#37-the-samplers) and the selections $s$ are in [3.4](#34-makeview-what-depends-on-the-view-only), so they are not repeated here. Each extension that has a lobe or a Fresnel term is a field of `bsdf::Material` (`bsdf.h.slang`), filled once per hit by `evaluateMaterial` (`gltf_material_eval.h.slang`); 4.13 lists the rest. Tags: **[Spec]** ratified by Khronos, **[Draft]** not ratified, **[Paper]** a published method, **[Ours]** our choice.

| Extension | Lobe it adds or changes | What it changes | Block |
|---|---|---|---|
| `ior` | ggx, btdf | Fresnel ($F_0$) and the indices of refraction | [4.1](#41-khr_materials_ior) |
| `specular` | ggx, diffuse | Fresnel endpoints ($\mathbf f_0$, $f_{90}$), hence $K$ and $k_T$ | [4.2](#42-khr_materials_specular) |
| `clearcoat` | adds coat | new $v$, $p$; share $k_c$; the base is scaled by $(1-k_c)$ | [4.3](#43-khr_materials_clearcoat) |
| `sheen` | adds sheen | new $v$ (density in 3.7); share $k_s$; the base is scaled by $(1-k_s)$ | [4.4](#44-khr_materials_sheen) |
| `transmission` | adds btdf | new $v$, $p$; selection; $k_T$; diffuse keeps $(1-t)$ | [4.5](#45-khr_materials_transmission) |
| `volume` | btdf, ggx | the btdf refracts (new $v$, $p$); Fresnel on the denser side; floor on the ggx share | [4.6](#46-khr_materials_volume) |
| `diffuse_transmission` [Draft] | adds dt | new $v$, $p$; selection; diffuse keeps $(1-t)(1-d)$ | [4.7](#47-khr_materials_diffuse_transmission-draft) |
| `anisotropy` | ggx | $D$, $G$ and the sampler use two roughnesses | [4.8](#48-khr_materials_anisotropy) |
| `iridescence` | ggx, metal | Fresnel (a thin film) | [4.9](#49-khr_materials_iridescence) |
| `dispersion` | btdf | the index depends on the wavelength | [4.10](#410-khr_materials_dispersion) |
| `retroreflection` | ggx, diffuse | $v$ and $p$ become a mix of two views | [4.11](#411-khr_materials_retroreflection) |
| `scatter` [Draft] | diffuse, dt, btdf; medium | moves weight from the btdf to the diffuse lobes; splits the medium | [4.12](#412-khr_materials_scatter-draft) |
| the rest | none | no lobe changes | [4.13](#413-extensions-that-add-no-lobe) |

Symbols: $t$ transmission, $d$ diffuse transmission, $m$ metallic, $c$ the base color, $k_{base}=(1-k_c)(1-k_s)$ (`View::base`), $k_T = 1-\max_3\mathbf F_d(N\!\cdot\!V)$ (`View::wT`, what the dielectric's Fresnel lets through).

### 4.1 `KHR_materials_ior`

The index of refraction $\eta$ of the dielectric, in place of the fixed 1.5: it sets the Fresnel at normal incidence and the indices of the refraction.

**[Spec]** ([`KHR_materials_ior`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_ior/README.md)):

$$
F_0(\eta) = \Big(\frac{\eta-1}{\eta+1}\Big)^2 .
$$

Where it differs: the two media of the boundary are $(\eta_1,\eta_2)=(1,\eta)$ from outside. An `ior` of 0 is the specification's "infinite index": $F_0=1$, so $F=1$ everywhere (with the default `specular` of 1).

**In the code.** `dielectricF0` (`bsdf_math.h.slang`); `evaluateMaterial` stores `Material::f0` and `Material::eta`; `dielectricFresnel` (`bsdf.h.slang`) reads them.

### 4.2 `KHR_materials_specular`

A strength $q$ and a color $\mathbf c_s$ for the dielectric's specular reflection.

**[Spec]** ([`KHR_materials_specular`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_specular/README.md#implementation)):

$$
\mathbf f_0 = \min\!\big(F_0(\eta)\,\mathbf c_s,\,1\big)\,q,\qquad f_{90} = q,\qquad \mathbf F_d = F(\mathbf f_0, f_{90}, |V\!\cdot\!H|).
$$

Where it differs: in total internal reflection ([4.6](#46-khr_materials_volume)) the Fresnel is 1, not scaled by $q$. The pair $(\mathbf f_0, f_{90})$ feeds the ggx lobe, the diffuse coupling ($K$, [5.2](#52-diffuse-coupling)) and $k_T$.

**In the code.** `Material::f0`, `Material::f90` (`evaluateMaterial`); `dielectricFresnel` evaluates $F$ with `schlick`; `diffuseCoupling` is $K$.

### 4.3 `KHR_materials_clearcoat`

A thin varnish over everything, with its own roughness and its own normal $N_c$. It is a lobe of its own, `kLobeCoat`.

**[Spec]** ([`KHR_materials_clearcoat`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_clearcoat/README.md)): a GGX BRDF of roughness $\alpha_c=r_c^2$ and a fixed index of 1.5. With the coat strength $q_c$, every cosine taken with $N_c$ (the Fresnel at $V\!\cdot\!N_c$, not $V\!\cdot\!H$):

$$
k_c = q_c\,F(\texttt{kCoatF0}, 1, |V\!\cdot\!N_c|),\qquad
v_{coat} = k_c\,D(\alpha_c; N_c, H)\,\mathrm{Vis}(\alpha_c; N_c\!\cdot\!V, N_c\!\cdot\!L)\,(N_c\!\cdot\!L).
$$

$D$ and $\mathrm{Vis}$ are in [2.3](#23-the-specular-brdf-d-g-and-the-visibility). The density $p_{coat}$ is the visible-normal density around $N_c$ ([3.7](#37-the-samplers)).

The coat leaves $(1-k_c)$ for the layers below it. A view beyond the coat plane is mirrored for the density so its support equals the support of the value. Emission also gets $(1-k_c)$, evaluated toward the observer on a hit, toward the receiver for a sampled triangle and along the launch direction for a photon. The triangle selection density still uses the constant emissive factor. See `emittedRadiance` in [pathtrace_functions.h.slang](../shaders/pathtrace_functions.h.slang).

**In the code.** `coatShare` (stored in `View::kc`), `coatTerms` ($v_{coat}$ and $p_{coat}$), `ggxD`, `ggxVisibility`, `lobeValue` (`kLobeCoat`). Its multiple scattering is in [5.1](#51-multiple-scattering).

### 4.4 `KHR_materials_sheen`

A layer of fabric microfibers: a lobe with the Charlie distribution, which also darkens what lies below it.

**[Spec]** ([`KHR_materials_sheen`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_sheen/README.md)), with $D_{ch}$ and $\mathrm{Vis}_{sh}$ from **[Paper]** [Estevez and Kulla 2017](https://fpsunflower.github.io/ckulla/data/s2017_pbs_imageworks_sheen.pdf), $\alpha_g=r_{sh}^2$:

$$
D_{ch} = \frac{(2 + 1/\alpha_g)\,\sin^{1/\alpha_g}\theta_h}{2\pi},\qquad
\mathrm{Vis}_{sh} = \frac{1}{\big(1 + \Lambda_{ch}(N\!\cdot\!V) + \Lambda_{ch}(N\!\cdot\!L)\big)\,4\,(N\!\cdot\!V)(N\!\cdot\!L)},
$$

$$
v_{sheen} = (1-k_c)\,\mathbf c_{sh}\,D_{ch}\,\mathrm{Vis}_{sh}\,(N\!\cdot\!L),\qquad
k_s = \max_3(\mathbf c_{sh})\,E_{sh}(V).
$$

$\Lambda_{ch}$ is the extension's fitted function. $E_{sh}$ is the directional albedo of the white sheen, from a baked table (1 without the table). Where it differs: we use the extension's simpler, view-only scaling $1-k_s$ of what lies below. The density $p_{sheen}$ is in [3.7](#37-the-samplers) (**[Ours]**: a v-cavity mirror of the Charlie half vector).

**In the code.** `sheenValue`, `sheenPdf`, `charlieD`, `charlieVisibility`, `charlieSampleH`; `makeView` computes the sheen scale from `Albedos::sheen`.

### 4.5 `KHR_materials_transmission`

Light that goes through the dielectric (glass, thin plastic) instead of being diffused. It is a lobe of its own, the btdf (`kLobeBtdf`).

**[Spec]** ([`KHR_materials_transmission`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_transmission/README.md)): the dielectric's base becomes `mix(diffuse_brdf, specular_btdf * baseColor, transmission)`. Without a thickness the surface is thin-walled: the ray is not bent, and the direction is mirrored to the other side. With $H_T=\operatorname{normalize}(V-2(N\!\cdot\!L)N+L)$ and the separable masking $G_1$ the extension prints:

$$
\hat f_{btdf} = \frac{D(H_T)\,G_1(V)\,G_1(L)}{4\,|N\!\cdot\!V|},\qquad
v_{btdf} = k_{base}\,(1-m)\,k_T\,t\;\mathbf c\;\hat f_{btdf},\qquad p_{btdf} = \frac{D(H_T)\,G_1(V)}{4\,|N\!\cdot\!V|},
$$

with $\mathbf c$ the base color (the transmission tint) and the isotropic roughness $\alpha_b$. Where it differs: the specification does not say at which angle the Fresnel in $k_T$ is taken for a transmitting lobe. **[Ours]**: $N\!\cdot\!V$, as the glTF Sample Renderer does. The diffuse lobe keeps the factor $(1-t)$.

**In the code.** `btdfTerms` ($\hat f_{btdf}$, $p_{btdf}$) and `btdfValue` (weights), `thinWalledHalfVector` (same $H_T$, for tests), `makeView` (`View::wT`), `sampleLobe` (reflects $V$ about a visible normal, mirrors $L_z$).

### 4.6 `KHR_materials_volume`

A thickness: the surface bounds a volume. For the BSDF this makes the btdf refract and changes the Fresnel seen from the denser side. The medium transport is in `khronos_pbr_appendices.md`, Appendix B.

**[Paper]** ([Walter et al. 2007](https://www.cs.cornell.edu/~srm/publications/EGSR07-btdf.pdf)), as the extension uses it. With $H_t=\operatorname{normalize}(\eta_1V+\eta_2L)$ flipped so that $N\!\cdot\!H_t>0$, $x_V=V\!\cdot\!H_t$, $x_L=-L\!\cdot\!H_t$, $\Delta=\eta_1x_V-\eta_2x_L$:

$$
\hat f_{btdf} = \frac{\eta_2^2\,D(H_t)\,G_1(V)\,G_1(L)\,x_V\,x_L}{|N\!\cdot\!V|\,\Delta^2},\qquad
p_{btdf} = \frac{\eta_2^2\,D(H_t)\,G_1(V)\,x_V\,x_L}{|N\!\cdot\!V|\,\Delta^2}.
$$

The value is $v_{btdf}$ of [4.5](#45-khr_materials_transmission) with this $\hat f_{btdf}$. **[Spec]** ([`KHR_materials_volume`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_volume/README.md#attenuation)), on the denser side ($\eta_1>\eta_2$): the Schlick term uses the cosine on the less dense side, $\mu_o^2=1-(\eta_1/\eta_2)^2(1-\mu^2)$ with $\mu=|V\cdot H|$, and $\mathbf F_d=\mathbf 1$ when $\mu_o^2\le0$ (total internal reflection).

Where it differs: total internal reflection belongs to the ggx lobe, not the btdf. With specular 0, $\mathbf F_d$ is 0 at $H=N$, yet tilted microfacets reflect totally; so `makeView` keeps a floor on the ggx share (`kMinSpecularShare`) for any dielectric that can reflect. **[Ours]**: when $\eta_1=\eta_2$ (`isIndexMatched`) the ray goes straight: a delta with $L=-V$ and density `kDirac`, and `evaluateMis` gives the lobe no value.

**Matching air exactly.** At equal indices the dielectric Fresnel term vanishes at every angle. Schlick with $F_0=0$ and $F_{90}=1$ still reflects $(1-\mu)^5$ of the light, especially at grazing angles. [glTF Appendix B.3.6.2](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation) describes this error.

The renderer pairs a volume with air. For an IOR of exactly 1, `isIndexMatchedVolume` requires positive thickness, full transmission after texturing, and zero metallic, clearcoat and iridescence factors. In that case `evaluateMaterial` sets $F_{90}=0$ as well, so the sampler can drop the dielectric reflection lobe. `getShadowTransmission` also sets the boundary Fresnel loss to zero. The medium still absorbs and scatters light. The separate `isIndexMatched` test for straight transmission uses a tolerance to avoid a degenerate half vector. That tolerance does not switch off reflection.

**In the code.** `isVolume`, `btdfTerms`, `dielectricFresnel` (`bsdf.h.slang`); `refractThrough` and `ggxSampleVndf` for the sampler; `refractionHalfVector` (same $H_t$, for tests); `btdfStraightWeight` for the delta; `extinctionCoefficient` (`bsdf_volume.h.slang`) for the medium.

### 4.7 `KHR_materials_diffuse_transmission` [Draft]

Light that diffuses through a thin object (a leaf, paper): a Lambertian lobe on the far side, `kLobeDt`.

**[Draft]** (a Release Candidate, not ratified: [`KHR_materials_diffuse_transmission`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_diffuse_transmission/README.md)): the base becomes `mix(diffuse_brdf, diffuse_btdf(color), diffuseTransmission)`. With $L$ below the surface and $\mathbf c_{dt}$ the color:

$$
v_{dt} = k_{base}\,(1-m)\,k_T\,(1-t)\,d\;\mathbf c_{dt}\;\frac{-N\!\cdot\!L}{\pi},\qquad p_{dt} = \frac{-N\!\cdot\!L}{\pi}.
$$

Where it differs: transmission overrides diffuse transmission (the factor $(1-t)$), and the diffuse reflection keeps $(1-t)(1-d)$.

**In the code.** `dtValue` (`bsdf.h.slang`); `lobeValue` gives the density for `kLobeDt`; `sampleLobe` mirrors `sampleCosineHemisphere` to the far side.

### 4.8 `KHR_materials_anisotropy`

A stretched highlight (brushed metal): GGX with two roughnesses, one along the tangent and one along the bitangent.

**[Spec]** ([`KHR_materials_anisotropy`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_anisotropy/README.md)), strength $a$:

$$
\alpha_t = \operatorname{mix}(\alpha, 1, a^2),\qquad \alpha_b = \alpha .
$$

$D$, $G_1$, $G_2$ and the visible-normal sampler use $(\alpha_x,\alpha_y)=(\alpha_t,\alpha_b)$ ([2.3](#23-the-specular-brdf-d-g-and-the-visibility)).

Where it differs: only the ggx lobe is anisotropic (the coat is isotropic, the btdf uses $\alpha_b$). The frame's tangent is turned to the anisotropy direction, so no lobe needs a special case. The extension's sample code clamps the anisotropic visibility to $[0,1]$; ours is $G_2/(4\,|N\!\cdot\!L|\,|N\!\cdot\!V|)$, unclamped. `evaluateMaterial` rotates the direction by the material's `anisotropyRotation` counter-clockwise, as the extension does: $(c\,x-s\,y,\;s\,x+c\,y)$ with $c=\cos	heta$, $s=\sin	heta$. The Khronos `AnisotropyRotationTest` asset checks it: its meshes slant the tangents 30° clockwise and the material's rotation must undo that.

**In the code.** `evaluateMaterial` (`core.alpha`, `setFrame`); `ggxD`, `ggxSmithT`, `ggxG1`, `ggxG2`, `ggxSampleVndf` take a `float2`; `anisotropicAlpha` (same formula, for tests).

### 4.9 `KHR_materials_iridescence`

A thin film (oil, a soap bubble): the reflectance depends on wavelength and angle. It changes the Fresnel of the ggx lobe and of the metal, not the lobe's shape.

**[Spec]** ([`KHR_materials_iridescence`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_iridescence/README.md#iridescence-fresnel)), film model of **[Paper]** [Belcour and Barla 2017](https://doi.org/10.1145/3072959.3073620), strength $\iota$:

$$
\mathbf F \leftarrow \operatorname{mix}(\mathbf F,\;\mathbf F_{film},\;\iota),\qquad \mathbf F_{film}\le1 .
$$

The film's model is in `khronos_pbr_appendices.md`, Appendix C. Where it differs, **[Ours]**: the film is evaluated once per hit at $N\!\cdot\!V$, as the glTF Sample Renderer does, not at $V\!\cdot\!H$ per direction. $k_T$ and the shares use the mixed Fresnel.

**In the code.** `iridescentFresnel` (`bsdf_thin_film.h.slang`); `filmOverDielectric`, `filmOverMetal` (once per hit in `makeView`: `View::filmD`, `View::filmM`); `dielectricFresnel` and `metalFresnel` do the `lerp`.

### 4.10 `KHR_materials_dispersion`

Glass whose index depends on the color of the light, so a prism splits white light. It acts on the refraction, so it needs `KHR_materials_volume`.

**[Spec]** ([`KHR_materials_dispersion`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_dispersion/README.md)): (with $n$ the index $\eta$) $n_F-n_C=(n_d-1)/A_d$, with the Abbe number $A_d=20/\text{dispersion}$. **[Ours]**: the Abbe relation that reproduces it at one wavelength $\lambda$ (nm):

$$
n(\lambda) = \max\!\Big(1,\; n_d + (n_d - 1)\,\frac{523655/\lambda^2 - 1.5168}{A_d}\Big).
$$

Where it differs, **[Ours]**: a path tracer can follow one wavelength per path (the extension's three-channel recipe is for rasterizers). A path that reaches dispersive glass without a wavelength draws one uniformly in $[\lambda_{min},\lambda_{max}]$ and tints the transmission by $(\lambda_{max}-\lambda_{min})\,\mathbf{rgb}(\lambda)$, so the average is white. The path keeps the wavelength only after a glossy transmission. `wavelengthToRgb` is our piecewise-linear fit of the CIE 2015 2-degree observer under D65, with no published source.

**In the code.** `dispersedIor`, `sampleWavelength`, `wavelengthWeight`, `wavelengthToRgb` (`bsdf_dispersion.h.slang`); `needsWavelength`, `takeWavelength`, `transmissionEta` (`bsdf.h.slang`). `dispersionHalfSpread` (`bsdf_math.h.slang`) is for the rasterizer only.

### 4.11 `KHR_materials_retroreflection`

A response that peaks back towards the viewer (road markings, safety clothing).

**[Spec]** ([`KHR_materials_retroreflection`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_retroreflection/README.md), ratified, [pull request 2610](https://github.com/KhronosGroup/glTF/pull/2610); model: **[Paper]** [Portsmouth et al., JCGT 15(1), 2026](https://jcgt.org/published/0015/01/04/)): each BRDF is blended with itself evaluated at the reflected view, with weight $\rho_r$:

$$
V_r = (-V_x, -V_y, V_z)\ \text{(local)},\qquad
v \leftarrow \operatorname{mix}\big(v(V, L),\; v(V_r, L),\; \rho_r\big).
$$

The second term uses $V_r$ for the half vector, the Fresnel and the masking.

Where it differs: only the ggx and diffuse lobes (the coat, the sheen and the btdfs are untouched). The two branches are two sampling techniques with densities $(1-\rho_r)\,p(V)$ and $\rho_r\,p(V_r)$; the sampler picks the branch with probability $\rho_r$ ([3.6](#36-sample)). **[Ours]**: the MIS pairs each branch with the light sample on its own ([3.5](#35-evaluatemis)).

**In the code.** `retroreflectedView` (`bsdf_math.h.slang`); `evaluateReflection` (the `lerp`), `evaluateMis` (loops over the two branches), `sampleLobe` (`bsdf_sample.h.slang`, draws the branch).

### 4.12 `KHR_materials_scatter` [Draft]

Light that scatters inside the object (skin, wax, milk), in two modes.

**[Draft]** ([`KHR_materials_scatter`](https://github.com/KhronosGroup/glTF/pull/2579), an open pull request: check its state before relying on a detail; phase function: [Henyey and Greenstein 1941](https://doi.org/10.1086/144246)). **Thick** (thickness above 0, path tracer only): the medium of `KHR_materials_volume` is split into scattering and absorption, with the Henyey-Greenstein phase function ($\theta$ the angle between the incident and the scattered direction of travel, $g>0$ forward):

$$
\boldsymbol\sigma_s = \boldsymbol\sigma_t\,\boldsymbol\rho_{ss},\qquad
\Phi_{HG}(\cos\theta) = \frac{1}{4\pi}\,\frac{1 - g^2}{(1 + g^2 - 2g\cos\theta)^{3/2}},
$$

where $\boldsymbol\rho_{ss}$ is the single-scattering albedo, the extension's inversion of the multiple-scattering albedo $\varsigma\,\mathbf c_{ms}$ (strength times multiscatter color). **Thin-walled** (thickness 0): the transmission becomes `mix(specular_btdf * baseColor, scatter_bsdf, strength)`, a Lambertian that sends the fraction $(1+g)/2$ of its energy through.

Where it differs, **[Ours]**: the thin-walled mode adds no lobe. `evaluateMaterial` moves the weight $t\cdot$strength from the btdf to the diffuse and dt lobes and recomputes their colors and the dt share, so the lobes of section 3 give the extension's mix. The rasterizer always takes the thin-walled mode. The medium transport is in `khronos_pbr_appendices.md`, Appendix B.

**In the code.** `multiToSingleScatterAlbedo` and the scatter block of `evaluateMaterial` (`gltf_material_eval.h.slang`); `Medium::scatterCoefficient`; `henyeyGreenstein`, `sampleHenyeyGreenstein`, `henyeyGreensteinPdf` (`bsdf_volume.h.slang`).

### 4.13 Extensions that add no lobe

| Extension | What the code does |
|---|---|
| `KHR_materials_emissive_strength` | The host folds the strength into `emissiveFactor` (`src/gltf_material_cache.cpp`); the shader reads it into `MaterialCore::emissive`. |
| `KHR_materials_unlit` | After emission the path tracer adds the base color weighted by the path throughput and ends the path. |
| `KHR_texture_transform` | `applyTextureTransform` on every texture read. |
| `KHR_materials_variants` | The host picks the material of a variant. |
| `KHR_materials_pbrSpecularGlossiness` (archived) | `convertSGToMR` converts it to metallic-roughness in `prepareMaterialCore` (`gltf_material_eval.h.slang`, called by `evaluateMaterialCore` and `evaluateMaterial`); a heuristic, **[Ours]**. |

---

## 5. Beyond the specification: what we add

Sections 5.1 and 5.2 are optional value corrections: they only multiply the value $v$ of a lobe and never change a density $p$ or a share $s$, so `evaluateMis` and `sample` keep their shape. Section 5.3 is different: its guards are numerical safety that the evaluation and the sampler still need, and they do touch the GGX density and the selection shares. Define `BSDF_MULTIPLE_SCATTERING` as 0 to drop 5.1 and `BSDF_DIFFUSE_COUPLING` as 0 to drop 5.2 (`bsdf_math.h.slang`); with both at 0, or with `noAlbedos()` (`bsdf.h.slang`), you get the plain formulas of sections 2 to 4, except that `noAlbedos()` makes the sheen take $E_{sh}=1$. Skip it on a first reading.

### 5.1 Multiple scattering

**Problem.** Light bounces between microfacets, and single-scattering GGX loses it, so a rough metal looks too dark.

**[Spec]** suggests compensating but gives no formula ([Microfacet Surfaces](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#microfacet-surfaces)). **[Paper]** [Turquin 2019](https://blog.selfshadow.com/publications/turquin/ms_comp_final.pdf):

$$
M = 1 + \mathbf f_0\Big(\frac1E - 1\Big)
$$

$E$ is the directional albedo of the GGX lobe at the view with $F = 1$, read from a baked table. $M \ge 1$, and $M = 1/E$ for $\mathbf f_0 = 1$, so a perfect reflector comes out at exactly 1.

**[Ours]** The specular value $v$ is multiplied by $M$, with $\mathbf f_0$ = the metal's color, the dielectric's $\mathbf f_0$, or `kCoatF0` for the coat. The BTDF gets no factor.

**In the code.** `lookupAlbedos` (`bsdf_tables.h.slang`) reads $E$ once per hit into the `View`. `multiScatterFactor` (`bsdf_math.h.slang`) is $M$. `multiScatter` (`bsdf.h.slang`) returns 1 without a table, and `ggxValue` and `coatTerms` multiply by it.

### 5.2 Diffuse coupling

**Problem.** The diffuse and the specular take the same light, so the diffuse must give back what the specular already reflected. With `fresnel_mix` a smooth plastic reflects more than it receives, and a sphere shows a bright ring at its rim.

**[Spec]** calls `fresnel_mix` "not very accurate" ([Coupling Diffuse and Specular Reflection](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#coupling-diffuse-and-specular-reflection)). **[Paper]** [Kulla and Conty 2017](https://blog.selfshadow.com/publications/s2017-shading-course/imageworks/s2017_pbs_imageworks_slides_v2.pdf):

$$
K(V, L) = \frac{(1 - E_s(V))\,(1 - E_s(L))}{1 - E_{avg}},\qquad
E_s(\mu) = \big[f_0\,(E - W) + f_{90}\,W\big]\,M .
$$

$E_s$ is the albedo of the dielectric specular as the BSDF evaluates it. $W$ is the part of $E$ that Schlick's $(1-V\cdot H)^5$ carries (the table's second channel), and $f_0$ is the largest channel of $\mathbf f_0$. $E_{avg}$ is $E_s$ evaluated at the view-averaged $E$ and $W$ (polynomial fits of the table's averages, `ggxAverageS`, `ggxAverageW`), not the average of $E_s$ itself.

**[Ours]** $K$ replaces $1 - \max_3 \mathbf F_d$ in the Lambert lobe:

$$
v_{diffuse} = k_{base}\,(1-m)\,K\,(1-t)(1-d)\,\mathbf c\,\frac{N\cdot L}{\pi}
$$

$K$ is symmetric in $V$ and $L$, so the lobe stays reciprocal. The view's half is computed once per hit; the light's half costs one table read per evaluation. Without a table, with a thin film, or on the denser side of a volume, `fresnel_mix` stays. The albedos come from baked tables; the fits are in `bsdf_math.h.slang` and `bsdf_tables.h.slang`.

**In the code.** `makeView` stores the view's half in `View::diffuseV` (`diffuseLeftView`; negative means `fresnel_mix`). `diffuseLeft` is the light's half and reads the table through `IAlbedoTable` (`LutAlbedoTable` on the GPU, `NoAlbedoTable` for none). `diffuseCoupling` and `diffuseValue` apply $K$.

### 5.3 Numerical guards

| Guard | Why | Where |
|---|---|---|
| roughness floor | GGX is undefined at $\alpha = 0$: a mirror would be NaN | `kMinRoughness`, `makeMaterial`, `prepareMaterialCore`; the coat roughness has its own floor in `evaluateMaterial` |
| view cosine floor | a normal map can put $V$ below the shading horizon; it is bent up | `kMinViewCos`, `makeView`, `coreView` |
| $D$ in the form $\alpha^2/(\pi(\sin^2\theta_h + \cos^2\theta_h\,\alpha^2)^2)$ | the printed form rounds to 0 in the denominator for a very smooth coat | `ggxD(alpha, h, n)` |
| dielectric specular share floor and cap | a reflection that Fresnel at $H = N$ rounds to 0 must still be drawn; the lobes below keep a share | `kMinSpecularShare`; the cap in `makeView`; `coreSpecularShare` |
| near-mirror lobe | no light sample lands in it: skip next-event estimation, give the BSDF sample the whole weight | `kMirrorAlpha`, `isMirror`, `isMirrorCore` |
| same index on both sides | the refraction half vector is zero: a delta | `isIndexMatched`, `kDirac` |
| floors on $E$ and $1 - E_{avg}$ | avoid dividing by zero in $M$ and $K$ | `multiScatterFactor`, `specularAlbedo`, `diffuseLeftView` |
| impossible sample (below the surface, zero density, non-finite weight) | it carries no light | `absorbed()` |

---

## Code map

| Math | Function | File |
|---|---|---|
| value $v$ and density $p$ of one lobe | `lobeValue` | `bsdf.h.slang` |
| $k_c$, $k_s$, $k_{base}$, $k_T$ and the selections $s$ | `makeView` → `View`; `lobeSelection` | `bsdf.h.slang` |
| the sum of the six lobes, $\hat f$ | `evaluate`, `evaluateReflection` | `bsdf.h.slang` |
| `MisResult`, `SampleResult`, `kEvent*`, `absorbed` | | `bsdf_core.h.slang` |
| the light-side MIS weight | `misWeight`, `addLobe` | `bsdf_core.h.slang`, `bsdf_sample.h.slang` |
| `evaluateMis` | `evaluateMis` | `bsdf_sample.h.slang` |
| `sample`: lobe choice, branch, direction, weight | `sample` → `sampleLobe`, `pickLobe` | `bsdf_sample.h.slang` |
| the samplers and their densities | `sampleCosineHemisphere`, `ggxSampleVndf`, `ggxVndfPdf`, `refractThrough`, `charlieSampleH` | `bsdf_math.h.slang` |
| the core material alone | `evaluateCore`, `evaluateMisCore`, `sampleCore` | `bsdf_core.h.slang` |
| thin film, medium, dispersion | `iridescentFresnel`; `Medium`, `henyeyGreenstein`; `dispersedIor` | `bsdf_thin_film.h.slang`, `bsdf_volume.h.slang`, `bsdf_dispersion.h.slang` |
| albedo tables (multiple scattering, coupling) | `lookupAlbedos` | `bsdf_tables.h.slang` |
| the BSDF-side MIS weights | `computeEnvHitMisWeight`, `computeEmitterHitMisWeight`, `computeSkySunHitMisWeight` | `pathtrace_functions.h.slang` |

---

## References

Links are as the documents print them. Entries marked "not verified" were not opened when the reference was written (2026-11-27).

**Specifications**

- Khronos Group, [glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html) (published 2.0.1), and its source on the [`main` branch](https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/Specification.adoc) (texts read at commit [`af9ae98`](https://github.com/KhronosGroup/glTF/commit/af9ae986616ed2b8d037f87d354e8749eb30e7c3)). Clauses used:
  [Appendix B of the specification, BRDF implementation](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#appendix-b-brdf-implementation),
  [Material structure](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#material-structure),
  [Microfacet surfaces](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#microfacet-surfaces),
  [Complete model](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#complete-model),
  [Implementation](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#implementation),
  [Specular BRDF](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#specular-brdf),
  [Diffuse BRDF](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#diffuse-brdf),
  [Fresnel](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#fresnel),
  [Metal and dielectric BRDF](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#metal-brdf-and-dielectric-brdf),
  [Masking-shadowing term and multiple scattering](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#masking-shadowing-term-and-multiple-scattering),
  [Coupling diffuse and specular reflection](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#coupling-diffuse-and-specular-reflection),
  [Metallic-roughness material](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#metallic-roughness-material).
- Khronos Group, [material and light extensions](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos): each README is linked in its page of section 3. Cited by name:
  [`KHR_materials_volume`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_volume/README.md#attenuation) (Attenuation),
  [`KHR_materials_retroreflection`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_retroreflection/README.md#retroreflection) (merged, [pull request 2610](https://github.com/KhronosGroup/glTF/pull/2610)),
  [`KHR_lights_punctual`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md#light-types) (Light Types),
  and `KHR_materials_scatter`, not yet on `main`: [pull request 2579](https://github.com/KhronosGroup/glTF/pull/2579) ([its files](https://github.com/KhronosGroup/glTF/pull/2579/files)).

**Papers and books**

- B. Walter, S. R. Marschner, H. Li, K. E. Torrance, [*Microfacet Models for Refraction through Rough Surfaces*](https://www.cs.cornell.edu/~srm/publications/EGSR07-btdf.pdf), Eurographics Symposium on Rendering (EGSR) 2007.
- E. Heitz, [*Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs*](https://jcgt.org/published/0003/02/03/), Journal of Computer Graphics Techniques (JCGT) 3(2), 2014.
- E. Heitz, [*Sampling the GGX Distribution of Visible Normals*](https://jcgt.org/published/0007/04/01/), JCGT 7(4), 2018 ([paper PDF](https://jcgt.org/published/0007/04/01/paper.pdf)). First version: E. Heitz, [*A Simpler and Exact Sampling Routine for the GGX Distribution of Visible Normals*](https://hal.science/hal-01509746), technical report, HAL hal-01509746, 2017 (title and identifier from a secondary source; not verified).
- A. Conty Estevez, C. Kulla, [*Production Friendly Microfacet Sheen BRDF*](https://fpsunflower.github.io/ckulla/data/s2017_pbs_imageworks_sheen.pdf), Sony Pictures Imageworks technical report, 2017.
- C. Kulla, A. Conty, [*Revisiting Physically Based Shading at Imageworks*](https://blog.selfshadow.com/publications/s2017-shading-course/imageworks/s2017_pbs_imageworks_slides_v2.pdf), SIGGRAPH 2017 course *Physically Based Shading in Theory and Practice* ([course page](https://blog.selfshadow.com/publications/s2017-shading-course/)). The old reference linked the slides as `.../imageworks/s2017_pbs_imageworks_slides.pdf` (without `_v2`).
- E. Turquin, [*Practical multiple scattering compensation for microfacet models*](https://blog.selfshadow.com/publications/turquin/ms_comp_final.pdf), Industrial Light & Magic, 2019.
- L. Belcour, P. Barla, [*A Practical Extension to Microfacet Theory for the Modeling of Varying Iridescence*](https://belcour.github.io/blog/research/publication/2017/05/01/brdf-thin-film.html), ACM Transactions on Graphics 36(4) (SIGGRAPH 2017), DOI [10.1145/3072959.3073620](https://doi.org/10.1145/3072959.3073620) (not verified: the publisher blocks automated access).
- J. Portsmouth, M. Raab, L. Belcour, F. Liu, [*The Minimal Retroreflective Microfacet Model*](https://jcgt.org/published/0015/01/04/), JCGT 15(1), 2026 ([paper PDF](https://jcgt.org/published/0015/01/04/paper.pdf)).
- T. Duff, J. Burgess, P. Christensen, C. Hery, A. Kensler, M. Liani, R. Villemin, [*Building an Orthonormal Basis, Revisited*](https://jcgt.org/published/0006/01/01/), JCGT 6(1), 2017 (`makeFrame`).
- E. Veach, L. J. Guibas, [*Optimally Combining Sampling Techniques for Monte Carlo Rendering*](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Veach95.pdf), SIGGRAPH 1995, DOI [10.1145/218380.218498](https://doi.org/10.1145/218380.218498) (the balance heuristic; the one-sample model).
- M. Pharr, W. Jakob, G. Humphreys, *Physically Based Rendering: From Theory to Implementation*, 3rd edition, 2016, online at [pbr-book.org](https://pbr-book.org/3ed-2018/): sections used,
  [11.2 Phase Functions](https://pbr-book.org/3ed-2018/Volume_Scattering/Phase_Functions),
  [13.6 2D Sampling with Multidimensional Transformations](https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/2D_Sampling_with_Multidimensional_Transformations) (13.6.3 cosine-weighted hemisphere),
  [13.7 Russian Roulette and Splitting](https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/Russian_Roulette_and_Splitting),
  [13.10 Importance Sampling](https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/Importance_Sampling) (13.10.1 Multiple Importance Sampling),
  [14.2 Sampling Light Sources](https://pbr-book.org/3ed-2018/Light_Transport_I_Surface_Reflection/Sampling_Light_Sources) (Sampling Triangles),
  [14.3 Direct Lighting](https://pbr-book.org/3ed-2018/Light_Transport_I_Surface_Reflection/Direct_Lighting),
  [15.2 Sampling Volume Scattering](https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/Sampling_Volume_Scattering).
- L. Henyey, J. Greenstein, [*Diffuse radiation in the Galaxy*](https://doi.org/10.1086/144246), Astrophysical Journal 93, 70-83, 1941 ([ADS](https://ui.adsabs.harvard.edu/abs/1941ApJ....93...70H/abstract); the DOI redirects to ADS, the page itself was not read).
- M. Binder, A. Keller, [*Massively Parallel Construction of Radix Tree Forests for the Efficient Sampling of Discrete Probability Distributions*](https://arxiv.org/abs/1901.05423), arXiv 1901.05423, 2019 (Section 2.6, the alias method, as the nvpro_core2 environment sampler cites it).
- M. D. Vose, *A Linear Algorithm for Generating Random Numbers with a Given Distribution*, IEEE Transactions on Software Engineering 17(9), 1991, DOI [10.1109/32.92917](https://doi.org/10.1109/32.92917) (the alias table of the emissive-triangle selection; the DOI redirects to IEEE Xplore, the page itself was not read).

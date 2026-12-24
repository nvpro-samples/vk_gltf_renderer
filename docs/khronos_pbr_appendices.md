# The Khronos PBR material: appendices

Details that sit behind [the math of `evaluateMis` and `sample`](khronos_pbr_implementation.md): mirror-only materials, the volume transport and the path estimator, the thin-film model, the rasterizer, the tests and known gaps, and the reference algorithm. Read the main document first, and these when you need the detail. The code is always right: if the text disagrees with it, the text is wrong.

---

## Appendix A. Mirror-only materials

**[Ours]** `bsdf::isMirror` says that every lobe of the material is a near mirror: $\alpha<\alpha_{mirror}$ (`kMirrorAlpha`, a lobe about a thousandth of a radian wide) for the GGX lobes (both $\alpha_t$ and $\alpha_b$, the BTDF's included) and for the coat; no diffuse or diffuse-transmission lobe, that is $(1-m)(1-t)=0$; no sheen. `isMirrorCore` is the test for the core material alone (a metal with $\alpha<\alpha_{mirror}$). The test sees the roughness after the path's roughness clamp ([Appendix B](#appendix-b-volume-transport-shadow-rays-and-the-path-estimator)).

For such a material the path tracer takes **no next-event sample from an area light or the environment**, and gives the BSDF sample the whole weight: `lastSamplePdf` $=$ `DIRAC`, so the next emitter or environment hit has $m^b=1$ and sees the background field, sun disk included, like any other delta bounce. A punctual light keeps its light sample: no BSDF ray can hit it, and its highlight on a polished surface needs it.

*Why.* A light chosen at random rarely lies in a lobe a thousandth of a radian wide. The light technique carries only a tiny fraction of the albedo at the threshold, and far less at the host's roughness floor, yet its density is positive, so a shadow ray was traced for a contribution of about zero. On `glass_of_water` (four smooth volume-glass materials) those shadow rays cost 7.1 ms of a 31 ms frame (RTX with SER); evaluating the BSDF for the light costs 0.3 ms. *Exactness.* With the light-side weights set to 0, the partition of unity of [section 3.8](khronos_pbr_implementation.md#38-why-the-two-halves-add-up-and-why-two-different-pdfs) holds trivially: one technique with weight 1. The estimator stays unbiased, and the mean of ten seeds of `glass_of_water` moved $-0.01\pm0.20\,\%$. *To revisit.* The threshold only decides where the light technique stops paying. A light sample for a lobe of width comparable to a sun disk ($\alpha\approx5\times10^{-3}$) would help, so the threshold must not be raised past that.

**In the code.** `isMirror`, `isMirrorCore`, `kMirrorAlpha` (`bsdf.h.slang`, `bsdf_core.h.slang`); the use is in `gltf_pathtrace.slang`.

---

## Appendix B. Volume transport, shadow rays and the path estimator

[Section 4.6](khronos_pbr_implementation.md#46-khr_materials_volume) and [section 4.12](khronos_pbr_implementation.md#412-khr_materials_scatter-draft) define the medium: the extinction $\boldsymbol\sigma_t$, the
scattering coefficient $\boldsymbol\sigma_s$ and the anisotropy $g$. This appendix is what the path tracer does with them: how it tracks the medium,
samples a free flight and a scattering direction, connects to lights through media, and ends a path. The specifications define the medium. The sampling
and the estimator are the code's. Everything here is in [`pathtrace_functions.h.slang`](../shaders/pathtrace_functions.h.slang),
[`raytracer_interface.h.slang`](../shaders/raytracer_interface.h.slang), [`gltf_pathtrace.slang`](../shaders/gltf_pathtrace.slang) and
[`bsdf_volume.h.slang`](../shaders/bsdf/bsdf_volume.h.slang). The tests are listed in [Appendix E](#appendix-e-tests-implementation-choices-and-known-gaps).

### B.1 The medium: coefficients and state

**[Spec]** [Attenuation](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_volume/README.md#attenuation):
$\sigma_t = -\ln(c)/d$ and Beer's law $T(x) = e^{-\sigma_t x} = c^{x/d}$, with $c$ the attenuation color and $d$ the attenuation distance.

*One definition of $\boldsymbol\sigma_t$.* `extinctionCoefficient` (`bsdf_volume.h.slang`) is the single definition. Beer's law, the free-flight sampling, the
scatter split and the shadow rays all call it, so they see the same medium. It calls `volumeAttenuationCoefficient` (`bsdf_math.h.slang`), which floors
$\mathbf a$ at the smallest normal float, so a black channel stays finite. `extinctionCoefficient` also floors $d$ at the smallest normal float, so an
invalid $d = 0$ cannot divide by zero. The host replaces $d \le 0$ by `FLT_MAX` (`gltf_material_cache.cpp`). The default $\mathbf a = 1$ gives
$\boldsymbol\sigma_t = 0$ whatever $d$ is.

*With scattering.* $\boldsymbol\sigma_t$ stays the total extinction, $\boldsymbol\sigma_t = \boldsymbol\sigma_a + \boldsymbol\sigma_s$. Adding $\boldsymbol\sigma_s$ on
top would count it twice. The path's medium (`VolumeMedium`, `makeVolumeMedium`) stores $\boldsymbol\sigma_a = \boldsymbol\sigma_t - \boldsymbol\sigma_s$ and
$\boldsymbol\sigma_s$ separately, with $\boldsymbol\sigma_s$ clamped to at most $\boldsymbol\sigma_t$, and `volumeExtinction` adds them back. **[Ours]**
Reason: a dense, high-albedo medium has $\sigma_a$ as a tiny difference of two large numbers ($\sigma_t = 2712$, $\sigma_s = 2711.6$). Recovering it by
subtraction destroys it under limited precision, and an albedo of 0.9999 can quantize to 1. Storing $\sigma_a$ keeps it exact.

*The path length.* The path tracer measures the distance along the path to the next surface, as the extension asks of a ray tracer. `thickness` only
selects thin-walled or volume. The thickness texture is a stand-in for rasterizers.

*Radiance convention.* Across a smooth interface, radiance scales by $(\eta_V/\eta_L)^2$. The sampler transports *basic radiance* $L/\eta^2$, where the
factors of entering and leaving a closed object cancel. Its weight is then independent of $\eta$. The BTDF value and density of
[section 4.6](khronos_pbr_implementation.md#46-khr_materials_volume) both carry $\eta_2^2$. It cancels in the sample weight and matters for next-event estimation and MIS, which use
the value and the density separately. Computed by quadrature of $p$ over the far hemisphere ($\alpha = 0.3$, view at 40°): $(\eta_1,\eta_2) = (1, 1.5)$
gives 1.0001, and 0.4445 $= 1/1.5^2$ without the factor. **[Ours]**

**Medium state.** The path tracks whether it is inside a volume (`pt.isInside`). A transmission event (`kEventTransmission`, specular or diffuse) through a
surface with `thickness` $> 0$ toggles it. This swaps $(\eta_1, \eta_2)$ at the next hit (`transmissionEta`), and on entering it captures the medium
(`makeVolumeMedium`). A thin-walled surface does not toggle. **[Ours]** One medium at a time: nested or overlapping media are not tracked (this needs a
medium stack in the path state). A camera inside a medium starts from the host's `cameraMedium`: `probeCameraMedium` (`gltf_pathtrace.slang`) detects it
automatically, or `cameraMediumMaterial` selects it explicitly.

**In the code.** `makeVolumeMedium(mat)`, `volumeExtinction(medium)` and `hasVolumeMedium(medium)` (`pathtrace_functions.h.slang`); the toggle is in
`pathTraceOneBounce` (`gltf_pathtrace.slang`).

### B.2 Free-flight sampling with spectral MIS

**[Ours]** The medium is homogeneous and chromatic, so the free-flight distance is sampled analytically: no delta tracking, no majorant. For one channel
the distance to the next collision has the density $\sigma_{t,c}\,e^{-\sigma_{t,c}t}$ and is drawn by inversion, $t = -\ln(u)/\sigma_{t,c}$. A channel with
$\sigma_{t,c} = 0$ never collides ([PBRT, section 15.2.1](https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/Sampling_Volume_Scattering)).

A channel $c$ is chosen with probability $P_c = \beta_c/\sum_{c'}\beta_{c'}$ (1/3 each if the throughput is 0). The same random number serves for the
distance: it is rescaled within the bucket it fell in, so a scatter event costs one `rand()` for the distance. The three channel densities are combined
with the balance heuristic. This is single-sample MIS over the channels ([Veach and Guibas 1995](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Veach95.pdf),
the one-sample model), the idea Kutz et al. develop for chromatic media under the name spectral MIS
([*Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes*, ACM TOG 36(4), SIGGRAPH 2017](https://doi.org/10.1145/3072959.3073665)).
The code comment says "spectral MIS" and cites no paper. Two guards keep the draw finite: $u$ is clamped to at most `VOLUME_RAND_CEIL`, just below 1 (
`rand` can return exactly 1, and the bucket remap needs $[0, 1)$), and the logarithm takes at least `VOLUME_RAND_FLOOR`, a tiny positive value. The densities and
weights are

$$
\bar p(t) = \sum_c P_c\,\sigma_{t,c}\,e^{-\sigma_{t,c}t}, \qquad
\boldsymbol\beta \leftarrow \boldsymbol\beta\,\frac{\boldsymbol\sigma_s\,e^{-\boldsymbol\sigma_t t}}{\bar p(t)} \;\;(t < s), \qquad
\boldsymbol\beta \leftarrow \boldsymbol\beta\,\frac{e^{-\boldsymbol\sigma_t s}}{\sum_c P_c\,e^{-\sigma_{t,c}s}} \;\;(\text{surface reached}),
$$

with $s$ the distance to the surface. **In the code.** `handleVolumeScatter(medium, hitDistance, ray, throughput, lastSamplePdf, seed)`
(`pathtrace_functions.h.slang`). It returns true only for a real scattering event.

*Why unbiased.* The light scattered toward the ray at distance $t$ enters, in channel $c$, with the factor $\sigma_{s,c}\,e^{-\sigma_{t,c}t}$ (the
transmittance up to $t$ times the scattering coefficient). The weight of a sample is that integrand over the density $\bar p(t)$ it was drawn from, the
mixture of the three channels. A ray that reaches the surface has the probability $e^{-\sigma_{t,c}s}$ in channel $c$, and the mixture
$\sum_c P_c\,e^{-\sigma_{t,c}s}$ over the channels. If every channel's transmittance underflows ($\bar p \le 0$) the path is absorbed. The absorption never
enters the weight of a scattering event separately: it is inside $e^{-\boldsymbol\sigma_t t}$. A grey medium has $\bar p = \sigma_t e^{-\sigma_t t}$ and the
weight is $\sigma_s/\sigma_t$, the single-scattering albedo. The channel weights follow the *throughput*, not the medium alone, so a path that has lost its
red keeps sampling green and blue.

*Why not a majorant.* **[Ours]** A single-majorant tracker would scatter every channel at the majorant's rate. The low-extinction channels would random-walk
too often. Their extra collisions are lossless null collisions, so their effective per-collision albedo, which sets the perceived color of a dense medium,
would drift towards 1. That breaks the multiple-scattering albedo mapping the extension is built on: a yellow `multiscatterColor` over a slightly red
`attenuationColor` came out pink. A correctly weighted majorant estimator is also unbiased; the fault was in the earlier treatment of channel-dependent null
collisions.

### B.3 The scattering event and the Henyey–Greenstein phase function

**[Paper]** Henyey and Greenstein, [*Diffuse radiation in the Galaxy*, Astrophysical Journal 93, 1941](https://doi.org/10.1086/144246). The parameter $g$ is the
`anisotropy` of the [`KHR_materials_scatter` proposal](https://github.com/KhronosGroup/glTF/pull/2579) (`scatterAnisotropy` in the host), $g > 0$ forward
([Draft], see [section 4.12](khronos_pbr_implementation.md#412-khr_materials_scatter-draft)). The sampler inverts the cumulative distribution in $\cos\theta$
([PBRT, section 11.2](https://pbr-book.org/3ed-2018/Volume_Scattering/Phase_Functions), which uses two outward-facing directions and therefore the opposite
sign of the direction dot product). Then $\varphi = 2\pi\xi_2$ about the propagation direction $\omega_i$, in a frame from `makeFrame`. $\cos\theta$ is
between the propagation direction before and after the event:

$$
p_{HG}(\cos\theta) = \frac{1}{4\pi}\,\frac{1 - g^2}{(1 + g^2 - 2g\cos\theta)^{3/2}}, \qquad
\cos\theta = \frac{1 + g^2 - \left(\dfrac{1 - g^2}{1 - g + 2g\xi_1}\right)^{2}}{2g} \;\; (\cos\theta = 1 - 2\xi_1 \text{ for a very small } |g|).
$$

In the code. `henyeyGreenstein`, `sampleHenyeyGreenstein(xi, g, wi)` and `henyeyGreensteinPdf(cosTheta, g)` (`bsdf_volume.h.slang`). The density reports a
degenerate value (0, NaN, infinity, as $|g| \to 1$) as `kDirac`.

Because the sampling matches the density, the phase function cancels against its own density: the weight of a scattering event is
$\boldsymbol\sigma_s e^{-\boldsymbol\sigma_t t}/\bar p$ alone (the first weight of B.2). The sampled density is stored in `lastSamplePdf`.

*Known mismatch.* For a very small non-zero $|g|$ the sampler uses a uniform direction while `henyeyGreensteinPdf` still evaluates the non-uniform density. Exact
cancellation does not hold in that branch. This is a small implementation mismatch, not an exact estimator. (Open item: align the small-$|g|$ sampler and the
density before claiming exact cancellation.)

*Direct lighting at the event.* `volumeScatterNEE` calls `sampleLights` with the light allowed on every side:

$$
\Delta \mathbf L = \boldsymbol\beta\,\frac{\mathbf L_e}{p_\ell}\;m^\ell\,p_{HG}(\cos\theta)\,\mathbf T_{sh},\qquad m^\ell = \frac{p_\ell}{p_\ell + p_{HG}}\;(1\text{ for a delta light}),
$$

with $\boldsymbol\beta$ the throughput *after* the scattering weight and $\mathbf T_{sh}$ the shadow transmittance of B.8, started inside the medium
(`initialInside = true`, with the medium's extinction). The code uses `radianceOverPdf` for $\mathbf L_e/p_\ell$. A light that gives nothing at this point
(a spot whose cone misses it) is skipped before the shadow ray. For ray query, `volumeScatterNEE` stores the
weighted sample in `BounceScratch` for the shadow trace shared with surface lighting. The ray tracing pipeline evaluates visibility
immediately. Both apply the same transmittance before volume roulette.

### B.4 Absorption-only media

**[Spec]** Beer–Lambert, [Attenuation](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_volume/README.md#attenuation).
Without scattering, `handleVolumeScatter` applies over each segment $s$ travelled inside

$$
\boldsymbol\beta \leftarrow \boldsymbol\beta\,e^{-\boldsymbol\sigma_t s},\qquad \boldsymbol\sigma_t = -\ln\mathbf c/d .
$$

The same path serves a medium whose largest scattering coefficient is below `VOLUME_MIN_SCATTER` or a build without `KHR_materials_scatter`:
the whole extinction, scattering included, is then treated as absorption. This function exists whenever `KHR_materials_volume` is on, not only with the
scatter extension, so a glass with a green `attenuationColor` looks green.

### B.5 Russian roulette in volumes

A scattering event is not a surface bounce: it does not count for the depth limit. The scattering count `scatterBounces` has its own budget.
After `VOLUME_FREE_BUDGET` events the path is subject to roulette with

$$
q = \min\big(\max_3\boldsymbol\beta + q_{floor},\; q_{cap}^{vol}\big),\qquad q_{floor} = \texttt{RR\_PCONT\_FLOOR},\quad q_{cap}^{vol} = \texttt{RR\_PCONT\_CAP\_VOLUME},
$$

and $\boldsymbol\beta$ is divided by $q$ when the path survives. **[Ours]** The cap is close to 1 so that a dense, non-absorbing medium, where $\boldsymbol\beta$
stays near 1, does not lose paths at every event. A lower cap would raise the variance or delay convergence. Roulette still divides the surviving weights by
$q$, so the cap does not darken the expected result. **In the code.** `processVolumeSegment` returns `eSurfaceHit` when the ray reaches the surface and `eVolumeContinue` after a scatter.
On `eVolumeContinue`, `pathTrace` samples direct lighting and applies volume roulette without incrementing the surface depth.

```mermaid
flowchart TD
    A["camera medium:<br/>probe or selected material"] --> B["trace the next segment"]
    B --> C{"scatter before the surface?"}
    C -- "yes" --> D["update throughput, choose direction,<br/>NEE and volume roulette;<br/>keep the medium and surface depth"]
    D --> B
    C -- "no" --> E["shade and sample the surface"]
    E --> F{"transmission through<br/>a boundary with thickness > 0?"}
    F -- "yes" --> G["toggle inside/outside;<br/>capture the medium when entering"]
    F -- "no" --> H["keep the medium"]
    G --> B
    H --> B
```

### B.6 Shadow rays: visibility and alpha

**In the code.** `TraceShadow(ray, seed, initialInside, initialExtinction, blockCasters)` (`raytracer_interface.h.slang`). A shadow ray from the hit to the light
returns $\mathbf T_{sh} \in [0, 1]^3$, and 0 if an opaque surface blocks it. Only an occluder is needed, not the nearest one, so the ray accepts the first
committed hit (`RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`). Instances that do not cast shadows are skipped by the cull mask.

*Alpha.* A surface with alpha coverage $a$ (the specification's alpha modes, evaluated by `getOpacity`) counts as a hit with probability $a$ and is passed
through with probability $1 - a$: one random number per candidate. The expected visibility behind a blocker is $1 - a$. This stochastic test is unbiased. Each hit
that counts multiplies $\mathbf T_{sh}$ by the medium transmittance of the segment before it (B.8) and by the surface's transmission (B.7). The ray ends early
with 0 when the largest channel of $\mathbf T_{sh}$ falls to `MIN_TRANSMISSION`.

The shadow ray of a bounce is traced at the end of the bounce, after the BSDF sample has been drawn, and multiplies the contribution prepared with
`evaluateMis` ([section 3.5](khronos_pbr_implementation.md#35-evaluatemis)).

### B.7 The transmission heuristic

**[Ours, biased]** When the path tracer's shadow-transmission option is on (`ePtShadowTransmission`), a transmissive surface crossed by the shadow ray multiplies
$\mathbf T_{sh}$ by

$$
\mathbf T = t\;\mathbf c_{factor}\,\big(1 - F(\eta, |\cos\theta_g|)\big)\,(1 - m)\,h(r),\qquad
h(r) = \operatorname{lerp}\big(0.65,\,1,\,1 - r^2\big).
$$

$t$ is the transmission (factor times texel). $\mathbf c_{factor}$ is the base color *factor* (not the texel). $F = $ `schlick`(`dielectricF0`$(\eta)$, 1,
$|\cos\theta_g|$) at the angle between the ray and the geometric normal, with $\eta = 1.5$ when `KHR_materials_ior` is off. $m$ is the metallic and $r$ the
roughness (factor times texel). The heuristic ignores refraction. It returns 0 when the option is off or when $t$ is at most `MIN_TRANSMISSION`, so by
default a surface is opaque to a shadow ray. Thin-walled `KHR_materials_scatter` scales $t$ by $1 - $ `scatterStrength`, because that part of the
transmission becomes a diffuse lobe that a straight-through ray must not pass. A caustic caster seen from a primary receiver is opaque too, when the photon
map carries its light (`blockCasters`).

This is a practical approximation, not the BTDF integral. It double-counts with BSDF-sampled paths that reach the light through the surface. It is the
renderer's own heuristic: neither the specification nor a paper defines it. **In the code.** `getShadowTransmission` (`pathtrace_functions.h.slang`).

### B.8 Media along shadow rays

Each segment travelled inside a volume multiplies $\mathbf T_{sh}$ by $e^{-\boldsymbol\sigma_t s}$, with the full extinction (absorption and out-scattering).
It is Beer–Lambert as in B.4, with the same $\boldsymbol\sigma_t$ as the path's medium (`extinctionCoefficient`), so the shadow ray sees the medium the random
walk does. Crossing a boundary with `thickness` $> 0$ toggles inside and outside, and on entering takes that surface's extinction. The last segment, up to the
light or the emitter, is attenuated too when the ray ends inside. A ray to infinity is not: one that thinks it ends inside crossed an open mesh and is left
unattenuated rather than black. The ray starts inside the medium the path is in (the scattering event of B.3 starts inside), or on the far side of a surface
that bounds a volume when the light is behind it.

Any-hit candidates do not arrive in distance order. The code uses the absolute difference between accepted hit distances (`prevHitT`), which is exact for a
single convex crossing. Multi-boundary shadow attenuation is approximate, especially for overlapping or non-convex volumes. **In the code.**
`shadowMediumTransmittance(isInside, extinction, segmentLength)` and `shadowTailTransmittance(ray, isInside, extinction, lastHitT)`
(`pathtrace_functions.h.slang`).

### B.9 Self-intersection

Rays start from offset origins, `safeOffsetRay` (`pathtrace_functions.h.slang`), after
[PBRT 4th edition, section 6.8.6 Robust Spawned Ray Origins](https://pbr-book.org/4ed/Shapes/Managing_Rounding_Error). The step is the hit's `offsetDistance`,
computed from the rounding error of the hit point (`get_hit.h.slang`). The offset is along the geometric normal, on the side the ray leaves. Emitter samples stop
short of the emitter.

### B.10 The path estimator

**State.** Radiance $\mathbf L = 0$, throughput $\boldsymbol\beta = 1$, the ray, `lastSamplePdf`, the wavelength (none yet, [section 4.10](khronos_pbr_implementation.md#410-khr_materials_dispersion)),
the medium.

**Loop** (`pathTrace`, `pathTraceOneBounce` in `gltf_pathtrace.slang`), per surface bounce:

1. Trace. On a miss, add $\boldsymbol\beta\,m^b\,\mathbf L_{env}$ (and the sun disk, with its own weight `computeSkySunHitMisWeight` after a non-delta bounce) and
   stop. After a delta event the ray reads the background with $m^b = 1$ (MIS of the environment: [section 3.8](khronos_pbr_implementation.md#38-why-the-two-halves-add-up-and-why-two-different-pdfs)).
2. Prepare the material ([section 3](khronos_pbr_implementation.md#3-the-two-calls-evaluatemis-and-sample)), and apply the roughness clamp (B.11).
3. Inside a medium, `processVolumeSegment`: either a scattering event (NEE with the phase function, a new direction, continue without shading the surface) or
   attenuation up to the surface.
4. Add emission, $\boldsymbol\beta\,m^b\,\mathbf e$, MIS-weighted against the light sampling of emitters.
5. Propose a dispersion wavelength if the surface needs one, **before** `lookupAlbedos` and `makeView` ([section 3.4](khronos_pbr_implementation.md#34-makeview-what-depends-on-the-view-only)).
   Then prepare next-event estimation with `evaluateMis`. Its shadow ray is traced later. This is skipped for a mirror-only material.
6. `bsdf::sample` ([section 3.6](khronos_pbr_implementation.md#36-sample)): $\boldsymbol\beta \leftarrow \boldsymbol\beta\cdot$`weight`, `lastSamplePdf` $\leftarrow$
   `pdf` (`DIRAC` for a mirror-only material). On absorption, the pending shadow ray is still traced and its contribution added before the path ends.
7. Russian roulette ([PBRT, section 13.7](https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/Russian_Roulette_and_Splitting)) once the surface depth has reached
   `RR_MIN_DEPTH` bounces, after the shadow ray's contribution has been added:

$$
q = \min\big(\max_3\boldsymbol\beta + q_{floor},\; q_{cap}\big),\qquad q_{floor} = \texttt{RR\_PCONT\_FLOOR},\quad q_{cap} = \texttt{RR\_PCONT\_CAP},
$$

   with $\boldsymbol\beta$ the throughput after this bounce's sample. Continue with probability $q$ and divide $\boldsymbol\beta$ by $q$. This is unbiased:
   $\mathbb E[\boldsymbol\beta'] = q\cdot\boldsymbol\beta/q = \boldsymbol\beta$. The floor keeps $q > 0$ and the cap keeps a non-zero chance of ending. Inside a scattering
   medium the budget is separate (B.5).

```mermaid
flowchart TD
    A["1 trace the ray"] --> B{"hit?"}
    B -- "no" --> C["add environment with MIS; stop"]
    B -- "yes" --> D["2 prepare the material"]
    D --> E{"3 medium event<br/>before the surface?"}
    E -- "yes" --> V["volume sample, NEE and volume roulette"]
    V --> A
    E -- "no" --> F["4 add emission with MIS"]
    F --> G["5 propose wavelength, then makeView;<br/>prepare surface NEE"]
    G --> H["6 sample the bounce; update throughput"]
    H --> S["trace any pending shadow ray;<br/>add its stored contribution"]
    S --> I{"sample absorbed?"}
    I -- "yes" --> Z["stop"]
    I -- "no" --> R["7 surface roulette and depth limit"]
    R --> A
```

### B.11 Biased controls and aerial perspective

Each of these changes the expectation. Where a control is a setting, the code owns its default.

- **Maximum depth** (`maxDepth`): truncation of the path.
- **Path roughness clamp** **[Ours]**. At each hit the base specular roughness pair $\boldsymbol\alpha = (\alpha_t, \alpha_b)$ (`core.alpha`, which the ggx
  and btdf lobes read) is raised, per component, to the largest value seen so far on the path (`PathTracerState::maxRoughness`). This suppresses fireflies:
  after a rough bounce, a smooth lobe would produce a sample with a very high weight. The coat's and the sheen's roughness are not clamped, and `isMirror`
  ([section 5.3](khronos_pbr_implementation.md#53-numerical-guards)) sees the clamped value. The clamp runs before the caustic classification reads the material, so that a path's glass is
  seen as authored by the photons.
- **Firefly clamp** **[Ours]** (`samplePixel`). A sample whose mean RGB, $\ell = (r + g + b)/3$, exceeds the threshold $\tau$ is scaled by $\tau/\ell$ to
  brightness $\tau$, keeping its hue. It is off when $\tau \le 0$. The clamp biases bright HDR highlights down. The caustic photon-map term is added after
  it, so the clamp does not dim the caustic peaks.
- **Denoisers**: see [denoising.md](denoising.md).
- **Straight-through shadow transmission**: B.7.
- **Aerial perspective** **[Ours]**. It is applied once to the finished path, not per bounce. It models the air in the *first* segment, between the eye and
  the first surface, and every later bounce reaches the eye through that same segment:

$$
\mathbf L_{seen} = \mathbf L_{path}\,\mathbf T_{air} + \mathbf L_{in},
$$

  with $\mathbf T_{air}$ the transmittance of the segment and $\mathbf L_{in}$ the in-scattered light. It applies to the physical sky only (`hasAerialPerspective`),
  and not to a miss: the sky radiance already integrated the whole atmosphere, and hazing it again would grey out the horizon. It is skipped when the
  camera ray lands on a shadow catcher (`firstHitHazed`).

  `marchAerialPerspective` (`aerial_perspective.h.slang`) marches the segment in $k = \operatorname{clamp}(\lceil d / d_{step}\rceil, 1, k_{max})$ steps, with the step length and the maximum set in `aerial_perspective.h.slang` (a room gets
  one). At the midpoint of step $i$, with extinction $\boldsymbol\sigma_e$ (Rayleigh and Mie extinction plus ozone absorption, floored at $10^{-9}$), the sun
  source $\mathbf S_{sun}$ (solar irradiance, the transmittance to the sun, the Rayleigh and Mie scattering with their phase functions) and an isotropic
  sky source $\mathbf S_{sky}$ (from the irradiance table, scaled by $1/4\pi$), the step is integrated in closed form for a constant source:

$$
\mathbf L_{in} \mathrel{+}= \mathbf T_{i}\,\frac{1 - e^{-\boldsymbol\sigma_e\,\Delta}}{\boldsymbol\sigma_e}\,(\mathbf S_{sun} + \mathbf S_{sky}),\qquad
\mathbf T_{i+1} = \mathbf T_i\,e^{-\boldsymbol\sigma_e\,\Delta}.
$$

  This form conserves energy when the step count drops. A march replaces the table lookup of the atmosphere model, because that table is stored in two halves
  (rays that meet the planet and rays that escape) which disagree near the horizon and drew a hard line across a distant mountain.

  The atmosphere knows nothing of the scene, so it treats every point as sunlit. One shadow ray corrects this without bias. The march picks one step with a
  probability proportional to the luminance of its sun term, a point inside it, and returns `sunEstimate`, the one-sample estimate of the sun's single scattering
  $\mathbf L_{sun}$. The path tracer traces a ray from that point toward the sun and replaces $\mathbf L_{sun}$ by $V\cdot$`sunEstimate`:

$$
\mathbf L_{in} \leftarrow \mathbf L_{in} + V\,\mathbf{sunEstimate} - \mathbf L_{sun}.
$$

  The air inside a helmet or a room is then dark, and shafts form where the sun gets through. The multiple-scattering term is light from the whole sky and stays
  unshadowed. The conversion assumes one scene unit is one metre (the glTF rule): the segment length in kilometres is $0.001\cdot$`aerialPerspectiveScale` times the
  distance, and the scale multiplies the distance, not an opacity. The eye sits at a fixed observer altitude whatever the scene's place, so the haze does not move
  with the camera. The model says nothing of the air between later bounces. The rasterizer applies the same march without the shadow ray (`applyAerialPerspective`,
  [Appendix D](#appendix-d-the-rasterizer-under-the-same-lobes)).

**Display.** Samples are averaged in linear HDR. Exposure, tone mapping and display encoding follow.

---

## Appendix C. The thin-film model of KHR_materials_iridescence

[Section 4.9](khronos_pbr_implementation.md#49-khr_materials_iridescence) gives the effect: $\mathbf F \leftarrow \operatorname{mix}(\mathbf F, \mathbf F_{film}, \iota)$. This appendix is the
film's reflectance $\mathbf F_{film}$ itself. **[Spec]** It is the extension's own GLSL (`iridescent_fresnel`,
[Iridescence Fresnel](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_iridescence/README.md#iridescence-fresnel)),
which is informative. The sections it draws on are
[Material Interfaces](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_iridescence/README.md#material-interfaces),
[Phase Shift](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_iridescence/README.md#phase-shift) and
[Analytic Spectral Integration](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_iridescence/README.md#analytic-spectral-integration).
**[Paper]** The model is Belcour and Barla, [A Practical Extension to Microfacet Theory for the Modeling of Varying Iridescence](https://hal.archives-ouvertes.fr/hal-01518344v2),
ACM Transactions on Graphics 36(4) (SIGGRAPH 2017), [doi:10.1145/3072959.3073620](https://doi.org/10.1145/3072959.3073620), with Schlick's approximation at both
interfaces. The code is [`bsdf_thin_film.h.slang`](../shaders/bsdf/bsdf_thin_film.h.slang). All constants are the extension's, not tuned here.

### C.1 Inputs and geometry

The strength is $\iota = $ `iridescenceFactor` $\times\,t_r$ and the thickness is $d = \operatorname{mix}(d_{min}, d_{max}, t_g)$ nm, with $d = d_{max}$ without a
texture. The film is off ($\iota = 0$) where $d = 0$ (`evaluateMaterial`). The film has index $n_1 = \eta_f$ (`iridescenceIor`) and thickness $d$. It lies between
air, $n_0 = 1$, and a base of normal-incidence reflectance $\mathbf f_0$: the dielectric's prepared $\mathbf f_0$ (it already includes the specular strength) or the
base color $\mathbf c$ for a metal. $\cos\theta_1$ is the cosine at the first interface, the view angle $N\cdot V$ ([section 4.9](khronos_pbr_implementation.md#49-khr_materials_iridescence)).

The base's index is derived per channel from the guarded reflectance $\mathbf f_0 + 10^{-4}$, the extension's guard against $f_0 = 1$. A guarded value of exactly 1
is replaced by 1.0001, so that the index stays finite. The replacement is not a clamp below 1: that would turn every larger $\mathbf f_0$ (white metals) into an
index above the film's and flip the phase shift the extension's own code gives them.

$$
n_2 = \frac{1 + \sqrt{f_0}}{1 - \sqrt{f_0}}, \qquad
\sin^2\theta_2 = \Big(\frac{n_0}{n_1}\Big)^2(1 - \cos^2\theta_1), \qquad
\text{OPD} = 2\,n_1\,d\cos\theta_2 .
$$

If $\sin^2\theta_2 > 1$ there is total internal reflection in the film and $\mathbf F_{film} = 1$.

**In the code.** `fresnel0ToIor` is $n_2$, `iridescentFresnel(outsideIor, filmIor, baseF0, thicknessNm, cosTheta1)` the whole function.

### C.2 Interfaces and phase shifts

$$
R_{12} = F_{Schlick}\big(\big(\tfrac{n_1 - n_0}{n_1 + n_0}\big)^2,\,1,\,\cos\theta_1\big),\qquad
\mathbf R_{23} = F_{Schlick}\big(\big(\tfrac{\mathbf n_2 - n_1}{\mathbf n_2 + n_1}\big)^2,\,1,\,\cos\theta_2\big),\qquad
T_{121} = 1 - R_{12}.
$$

The phase shift of an interface is $\pi$ when the light goes to the lower index, and 0 otherwise:

$$
\phi_{12} = \pi\,[n_1 < n_0],\quad \phi_{21} = \pi - \phi_{12},\quad \boldsymbol\phi_{23} = \pi\,[\mathbf n_2 < n_1]\ \text{(per channel)},\quad \boldsymbol\phi = \phi_{21} + \boldsymbol\phi_{23}.
$$

**In the code.** `iorToFresnel0` (the reflectance at normal incidence from two indices) and `schlick` (`bsdf_math.h.slang`).

### C.3 Analytic spectral integration

The integral over the wavelengths is done analytically, to second order in the interference terms. With
$\mathbf R_{123} = \operatorname{clamp}(R_{12}\mathbf R_{23},\,10^{-5},\,0.9999)$:

$$
\mathbf F_{film} = \max\!\Big(0,\; R_{12} + \mathbf R_s + 2\sum_{m=1}^{2} \mathbf C_m\; \mathbf S(m\,\text{OPD},\; m\,\boldsymbol\phi)\Big),\qquad
\mathbf R_s = \frac{T_{121}^2\,\mathbf R_{23}}{1 - \mathbf R_{123}},\quad
\mathbf C_m = (\mathbf R_s - T_{121})\,\mathbf R_{123}^{\,m/2}.
$$

$R_{12} + \mathbf R_s$ is the mean over the wavelengths (the $m = 0$ term). The terms $m = 1, 2$ are the first two interference orders. The code multiplies
$\mathbf C_m$ by $\sqrt{\mathbf R_{123}}$ once per order. The result can exceed 1 (1.23 on the test grid). The caller clamps it to 1 (`filmOverDielectric`,
`filmOverMetal` in `bsdf.h.slang`), so that the base weight $1 - \max_3\mathbf F_d$ stays non-negative. **[Ours]**

### C.4 The sensitivity function

$\mathbf S(\text{OPD}, \boldsymbol\varphi)$ is the sensitivity of the eye to the interference term of that order. **[Spec]** It is the extension's fit of the CIE color
matching functions by Gaussians in the phase $\varrho = 2\pi\,\text{OPD}\cdot 10^{-9}$ (the OPD is in nm). Per channel $i$ of CIE XYZ:

$$
\xi_i = a_i\sqrt{2\pi v_i}\,\cos(p_i\varrho + \varphi_i)\,e^{-v_i\varrho^2},
$$

$$
\mathbf a = (5.4856,\ 4.4201,\ 5.2481)\times10^{-13},\quad
\mathbf p = (1.6810,\ 1.7953,\ 2.2084)\times10^{6},\quad
\mathbf v = (4.3278,\ 9.3046,\ 6.6121)\times10^{9}.
$$

The X channel has a second Gaussian:

$$
\xi_X \mathrel{+}= 9.7470\times10^{-14}\sqrt{2\pi\cdot4.5282\times10^{9}}\;\cos(2.2399\times10^{6}\varrho + \varphi_X)\,e^{-4.5282\times10^{9}\varrho^2}.
$$

$\boldsymbol\xi$ is divided by $1.0685\times10^{-7}$ and converted from XYZ to linear Rec. 709 RGB with the extension's matrix:

$$
\begin{pmatrix} R \\ G \\ B \end{pmatrix} =
\begin{pmatrix}
 3.2404542 & -1.5371385 & -0.4985314\\
-0.9692660 &  1.8760108 &  0.0415560\\
 0.0556434 & -0.2040259 &  1.0572252
\end{pmatrix}
\begin{pmatrix} \xi_X \\ \xi_Y \\ \xi_Z \end{pmatrix}.
$$

**In the code.** `thinFilmSensitivity(opd, shift)` (`bsdf_thin_film.h.slang`). The tests compare the function with a separate transcription of the extension's
GLSL ([Appendix E](#appendix-e-tests-implementation-choices-and-known-gaps)).

### C.5 The guards

| Guard | Why |
|---|---|
| $\mathbf f_0 + 10^{-4}$, and 1.0001 when that is exactly 1 | the base index $n_2$ is infinite at $f_0 = 1$ (C.1) |
| $\sin^2\theta_2 > 1 \Rightarrow \mathbf F_{film} = 1$ | total internal reflection in the film: no refracted ray |
| $\mathbf R_{123} \in [10^{-5}, 0.9999]$ | keeps $1/(1 - \mathbf R_{123})$ and $\sqrt{\mathbf R_{123}}$ finite |
| $\max(0, \cdot)$ on the sum | the second-order truncation can go slightly negative |
| $\min(\mathbf F_{film}, 1)$ at the caller | the base weight $1 - \max_3\mathbf F_d$ stays $\ge 0$ |

## Appendix D. The rasterizer under the same lobes

The rasterizer (`shaders/gltf_raster.slang`) shades the same `bsdf::Material` through the same lobes (`RAS-1`: it includes `bsdf/` only), so a change of a lobe reaches both. It cannot sum over directions, so the Monte Carlo estimate becomes closed forms: a punctual light calls the lobes at its one direction, and the environment is the lobes' **split sum** over two prefiltered cubemaps (`shaders/bsdf/bsdf_ambient.h.slang`). No nvpro_core2 BSDF or `pbr_*` header is involved: only data comes from nvpro_core2 (the two cubemaps and the albedo tables of [section 5.1](khronos_pbr_implementation.md#51-multiple-scattering)). It has no shadows and no interreflection.

### D.1 Punctual lights

**[Spec]** [`KHR_lights_punctual`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md#light-types) gives the intensity at the surface, $\mathbf I$ (attenuation, times the profile of `EXT_lights_ies`). With $\mathbf p$ the vector from the surface to the light and $L = \mathbf p/|\mathbf p|$:

$$
\mathbf I\,\Big[\hat f_{refl}(V, L) + \mathbf T_b\,\hat f_{btdf}(V, L') + \mathbf T_d\,\hat f_{dt}(V, L)\Big],\qquad
L' = \frac{\mathbf p - \mathbf r}{|\mathbf p - \mathbf r|}.
$$

$\hat f_{refl}$ is the four reflecting lobes (coat, sheen, ggx, diffuse, with the retroreflection mix of [section 4.11](khronos_pbr_implementation.md#411-khr_materials_retroreflection)). $\hat f_{btdf}$ and $\hat f_{dt}$ are the two transmitting lobes. The surface is a thin wall (D.3), so the specular transmission sees the light where it would be after the slab: $\mathbf r$ is the refracted view times the thickness and the model scale (the Sample Renderer's `getVolumeTransmissionRay`). The diffuse transmission keeps $L$. $\mathbf T_b$ and $\mathbf T_d$ are Beer's law ([section 4.6](khronos_pbr_implementation.md#46-khr_materials_volume)) over $|\mathbf r|$ and over the mean world thickness. A light behind a surface that has a transmitting lobe is not culled (`lightCullNormal`, shared with the path tracer's `sampleLights`): the lobes decide.

**In the code.** `shadeLight` (`gltf_raster.slang`) calls `bsdf::evaluateReflection` and `bsdf::lobeValue` (`kLobeBtdf`, `kLobeDt`); `singleLightContribution` and `lightCullNormal` are in `common.h.slang`; `slabTransmittance` gives $\mathbf T_b$, $\mathbf T_d$.

### D.2 Environment light

**[Paper]** For a lobe smooth enough to leave the integral, the environment term is the lobe's directional albedo times the environment blurred to the lobe's width (the split sum of [Karis 2013](#references-appendices)):

$$
\int \hat f(V,L)\,L_i(L)\,dL \;\approx\; \bar f(V)\;\bar L_i .
$$

The specification is silent on image-based lighting; the Sample Renderer (`ibl.glsl`) is the reference practice. With the view's $E$ and $B$ (the GGX table of [section 5.1](khronos_pbr_implementation.md#51-multiple-scattering); $B$ is the part carried by Schlick's $(1-V\cdot H)^5$), Schlick is linear in that term, so the albedo of the specular with its Fresnel is $\mathbf F_0(E-B) + F_{90}B$, times Turquin's $M(E,\mathbf F_0)$. The six lobes:

| Lobe | Weight | Environment looked up |
|---|---|---|
| coat | $k_c\,E_c\,M(E_c, 0.04)$ | glossy, $V$ mirrored about the coat normal, coat roughness |
| sheen | $(1-k_c)\,\mathbf c_{sh}\,E_{sh}$ | cosine-blurred, $V$ mirrored about $N$ |
| ggx | $b\,[(1-m)\mathbf R_d + m\mathbf R_m]$ | glossy, $V$ mirrored about $N$ |
| diffuse | $b\,(1-m)(1-t)(1-dt)(1-\max_3\mathbf R_d)\,\mathbf c$ | cosine-blurred, along $N$ |
| btdf | $b\,(1-m)\,k_T\,E\,t\,\mathbf c_t$ | what is behind the surface (D.3) |
| dt | $b\,(1-m)\,k_T\,(1-t)\,dt\,\mathbf c_{dt}\,\mathbf T_d$ | cosine-blurred, along $-N$ |

$$
\mathbf R_d = [\mathbf F_0(E-B) + F_{90}B]\,M(E,\mathbf F_0),\qquad
\mathbf R_m = [\mathbf c\,(E-B) + B]\,M(E,\mathbf c).
$$

Under a thin film, $[\,\cdot\,] \to \operatorname{mix}([\,\cdot\,], \mathbf F_{film}E, \iota)$ ([section 4.9](khronos_pbr_implementation.md#49-khr_materials_iridescence)). Occlusion multiplies this indirect light only. Emission is scaled by $1-k_c$.

**In the code.** `bsdf::ambient` (`bsdf_ambient.h.slang`) sums the table; the environment is the interface `IEnvironment` (`diffuse`, `glossy`), so the CPU tests supply their own. `multiScatter` is $M$.

**The specular lookup.** The prefiltered cube is read along $\operatorname{reflect}(-V, n)$ (`mirrorAbout`), blurred to $r = \sqrt{\alpha_b}$ (`specularRadiance`). For an anisotropic lobe, $n$ is bent towards the stretched direction as the Sample Renderer's `getIBLRadianceAnisotropy` does (**[C]**, from [`ibl.glsl`](https://github.com/KhronosGroup/glTF-Sample-Renderer/blob/main/source/Renderer/shaders/ibl.glsl)):

$$
n \leftarrow \operatorname{normalize}\big(\operatorname{mix}(n_s, N, \kappa^4)\big),\quad n_s = (B\times V)\times B,\quad \kappa = 1 - a(1-r),\quad a = \sqrt{\operatorname{clamp}\tfrac{\alpha_t-\alpha_b}{\max(1-\alpha_b,\,10^{-5})}}.
$$

### D.3 What passes through

The rasterizer cannot measure a path through a medium. It captures the opaque image with a mip chain; a transmissive fragment then reads the capture where its view ray, refracted through a slab of `thickness`, leaves it. The mip follows the roughness (`applyIorToRoughness`); dispersion reads one channel per index (`dispersionHalfSpread`); the medium attenuates the sample. That radiance is `behind` in the btdf row. The lobes are thin-walled: the fragment shader reads `thickness`, then sets it to 0.

**In the code.** `getIBLVolumeRefraction` (`gltf_raster.slang`).

### D.4 Implementation choices [C]

| Topic | The specification | The code | Revisit |
|---|---|---|---|
| Split sum (`AMB-1`) | silent on IBL | albedo of each lobe times the prefiltered environment | a lobe wider than the prefilter, or a sharp bright feature behind a rough lobe |
| Weights (`AMB-2`) | sections 2 and 4 | lobe integrals when the tables are exact (not for mean-roughness anisotropy or denser-side total reflection) | nothing |
| Diffuse (`AMB-3`) | `fresnel_mix` per direction | $1-\max_3\mathbf R_d$, the coupled lobe's integral ([section 5.2](khronos_pbr_implementation.md#52-diffuse-coupling)); under a film the error is up to 0.06 | the film |
| Specular transmission (`AMB-4`) | the BTDF | $k_T\,E\,t$ times the screen; $E$ lacks the BTDF's separable masking, off by 0.053 at most | a BTDF table |
| Lookups (`AMB-5`), coat (`AMB-6`) | silent | as the table above; no coat term when $N_c\cdot V\le0$; the sheen reads the cosine-blurred cube, not a Charlie prefilter (too soft at low roughness) | a Charlie prefilter |
| Thin wall with a slab (`RAS-2`) | thickness only with volume | every surface is thin-walled; `thickness` sets the screen offset, the light shift and Beer's length. A clear pane reads 0.488 (path tracer 0.489) | an image check (`todo`) |
| Second pass (`RAS-3`) | n/a | the opaque pass discards transmissive fragments (no capture yet; drawn, a clear pane reads 0.248) | nothing |
| Emission, occlusion (`RAS-4`) | emission scaled by $1-cF_c$; occlusion SHOULD be ignored when the renderer computes indirect light | emission $\times(1-k_c)$; occlusion on the environment only | with `CC-5` |

### D.5 What it matches

White furnace, tables exact (`sample` suite, items 6 and 7): the reflecting lobes equal the integral of the lobes to 2e-3 for a metal, a coat, a clear glass and a material without specular, to 1e-3 with a dielectric diffuse, to 0.06 under a thin film. The diffuse transmission is exact; the specular transmission is within 0.053. Each lookup direction matches its recipe (below 3e-7). Against the path tracer on 30 glTF Sample Asset scenes (RMS over the image mean, measured for the old reference, not re-measured): `CompareRoughness` 0.047, `DamagedHelmet` 0.141, `TransmissionTest` 0.509.

---

## Appendix E. Tests, implementation choices and known gaps

For maintainers. The clause-to-check traceability is not copied here: [`tests/bsdf/CONFORMANCE.md`](../tests/bsdf/CONFORMANCE.md) lists every clause of the specification with its check and status, and [`tests/bsdf/README.md`](../tests/bsdf/README.md) describes each suite.

### E.1 The test suite

The shaders compile to C++ with `slangc` and run on the CPU (`clang++`, `g++` or `c++`; not MSVC `cl`).

```text
python tests/bsdf/run_tests.py          # all suites
python tests/bsdf/run_tests.py math     # table, math, compose, couple or sample
```

| Suite | Checks | Against |
|---|---|---|
| `table` | the GGX table baked by nvpro_core2 (A + B), 4 roughnesses, 4 views | the exact albedo of the specification's BRDF, by quadrature |
| `math` | GGX, Smith, visible-normal sampling, Fresnel, refraction, Charlie, thin film, volume, dispersion, frame | transcriptions of the specification's formulas and the extensions' GLSL, identities, quadrature |
| `compose` | the whole BSDF, every extension, random $(V,L)$, 31 presets; the core of `bsdf_core.h.slang` against the full BSDF with extensions off and no tables | `spec_oracle.h.slang`, the specification as one function |
| `couple` | the coupled diffuse: albedo against $1-E$, furnace, reciprocity, the fits of $E_{avg}$ | an exact table by quadrature |
| `sample` | the sampler against its own evaluation, 29 presets: histograms, non-absorbed share, weights, MIS partition of unity, retroreflection, furnaces, the same-index delta, and the rasterizer's `bsdf::ambient` | quadrature of the same functions |

Mutation tests (single-formula breaks) show each check detects what it covers: 23 in `bsdf_math`, 28 in `bsdf.h.slang`, 20 in the sampler. A passing test shows agreement at its inputs and tolerances, not equivalence everywhere, and the oracle is itself a reading of the specification. In `tests/bsdf/scenes/`, `check_furnace_sphere.py` renders white dielectric and sheen-covered spheres that must match the environment; `make_glass_scene.py` writes the panes of `RAS-2`.

### E.2 Specification revisions

The published 2.0.1 page (2021) prints the separable Smith $G$ and no occlusion sentence for path tracers. `main` prints the height-correlated $G$ (since 2026-01-25) and "SHOULD ignore the occlusion texture" (since 2026-10-12). Both are informative or SHOULD, so either reading conforms. The code follows `main` ([section 2.3](khronos_pbr_implementation.md#23-the-specular-brdf-d-g-and-the-visibility)).

### E.3 Implementation choices [C], by section

Each row is a place where the specification leaves room or the code does otherwise. The specification defines values only: every sampling density, selection and MIS weight is the code's own, pinned by `INV-2` (a density is what the sampler draws). Check IDs are rows of `CONFORMANCE.md`.

| Topic | The specification | The code | Revisit |
|---|---|---|---|
| Zero below the surface, [2.3](khronos_pbr_implementation.md#23-the-specular-brdf-d-g-and-the-visibility) (`CORE-10`) | Heaviside on $H\cdot L$, $H\cdot V$ only | reflection lobes 0 for $N\cdot L\le0$, all lobes 0 for $N\cdot V\le0$ | nothing |
| Roughness floor, [5.3](khronos_pbr_implementation.md#53-numerical-guards) (`CORE-9`) | $\alpha=0$ cannot be evaluated; remedy open | `kMinRoughness` for the base and the sheen, a separate floor for the coat; stable $D$ | a normative mirror path needs a delta for smooth surfaces |
| Occlusion, [2.1](khronos_pbr_implementation.md#21-inputs-and-the-frame) (`CORE-14`) | SHOULD be ignored if indirect light is computed | path tracer ignores it; rasterizer applies it | nothing |
| Frame, [2.1](khronos_pbr_implementation.md#21-inputs-and-the-frame) (`CORE-15`) | silent | `setFrame`: orthonormal, unit coat normal | nothing |
| Height-correlated $G$, [2.3](khronos_pbr_implementation.md#23-the-specular-brdf-d-g-and-the-visibility) (`CORE-4`) | 2.0.1 separable, `main` height-correlated | `main` form: `ggxG2`, oracle, table | one function plus the table bake |
| Multiple scattering, [5.1](khronos_pbr_implementation.md#51-multiple-scattering) (`CORE-8`, `INV-4`) | "whenever possible", no formula | Turquin's $M$ on ggx and coat; anisotropic lobe uses the mean roughness; none on the btdf | replace `multiScatterFactor`; view-only, so densities do not change |
| Diffuse coupling, [5.2](khronos_pbr_implementation.md#52-diffuse-coupling) (`CORE-16`) | `fresnel_mix`, "not very accurate" | Kulla and Conty coupling from the table; `fresnel_mix` without table, for a metal, under a film, on the denser side of a volume | a specification that names a coupling |
| Reciprocity, energy (`CORE-8`, open) | BRDFs MUST be positive, reciprocal, energy conserving | furnaces check energy; only the diffuse lobe is checked reciprocal; $k_c$, $k_s$, $M$, $k_T$ are view-only, not reciprocal | agree a scope |
| Core alone, [3.6](khronos_pbr_implementation.md#36-sample), [5.3](khronos_pbr_implementation.md#53-numerical-guards) | n/a | `coreSpecularShare` (floor `kMinSpecularShare`, a cap just below 1); near mirror below `kMirrorAlpha` (`isMirror`, `isMirrorCore`) | nothing |
| Dielectric's selection share, [3.4](khronos_pbr_implementation.md#34-makeview-what-depends-on-the-view-only) | values only | $p=\operatorname{clamp}(\tfrac13\sum\mathbf F_d(N\cdot V),p_{floor},s_{max})$; $p_{floor}=$ `kMinSpecularShare` if the dielectric can reflect | nothing: any positive share is unbiased |
| `ior` 0, [4.1](khronos_pbr_implementation.md#41-khr_materials_ior) (`IOR-3`, `IOR-4`) | $F=1$, dispersion none | both done; refraction at `ior` 0 unchecked | add the check |
| Emission under the coat, [4.3](khronos_pbr_implementation.md#43-khr_materials_clearcoat) (`CC-5`) | $\mathbf e(1-cF_c)$ | hits, light samples and photons | [render test](../tests/render/emissive_texture.py) covers visible and sampled emission |
| Coat normal, [4.3](khronos_pbr_implementation.md#43-khr_materials_clearcoat) (`CC-4`, fixed) | no mapping without `clearcoatNormalTexture` | $N_c$ is the interpolated vertex normal | automated check |
| Sheen scaling, [4.4](khronos_pbr_implementation.md#44-khr_materials_sheen) (`SH-4`, `SH-7`) | view-only form allowed; no clamp on the visibility | view-only $1-\max_3(\mathbf c_{sh})E_{sh}$; no clamp (the Sample Renderer clamps to 1) | two-direction form; add the clamp |
| Sheen sampler, table | no sampler | v-cavity sampler; $E_{sh}$ from the table, no fallback | a fallback fit |
| Fresnel angle of transmission, [4.5](khronos_pbr_implementation.md#45-khr_materials_transmission) (`TR-6`) | not stated | $k_T=1-\max_3\mathbf F_d(N\cdot V)$ | if the angle is named |
| Masking in the BTDF, [4.5](khronos_pbr_implementation.md#45-khr_materials_transmission) (`TR-3`) | separable | separable; weight is $G_1(L)$ | with the specification |
| Total internal reflection, [4.6](khronos_pbr_implementation.md#46-khr_materials_volume) (`VOL-4`, `SPC-5`) | Fresnel given; lobe not | the ggx lobe, once; btdf zero on the view's side | move to `btdfTerms`, keep the furnace at 1 |
| Same-index boundary ([4.6](khronos_pbr_implementation.md#46-khr_materials_volume), `VOL-7`, `VOL-8`) | Appendix B.3.6.2 discusses excess Schlick reflection | Straight transmission (`isIndexMatched`) and zero dielectric reflection for qualifying volumes matching air exactly (`isIndexMatchedVolume`) | Nested media would need the surrounding index |
| Basic radiance, one medium | not stated | transports $L/\eta^2$; nested media not tracked | a medium stack |
| Diffuse transmission, [4.7](khronos_pbr_implementation.md#47-khr_materials_diffuse_transmission-draft) | BTDF $\mathbf c_{dt}/\pi$ | lights reach from both sides (`lightsFromBothSides`, `lightCullNormal`) | if the extension changes (draft) |
| Anisotropy, [4.8](khronos_pbr_implementation.md#48-khr_materials_anisotropy) | visibility clamped to $[0,1]$ | unclamped; other lobes isotropic | nothing |
| Iridescence, [4.9](khronos_pbr_implementation.md#49-khr_materials_iridescence) (`IRI-8`, `IRI-5`, `IRI-3`, `IRI-6`) | film at $\theta_1$; GLSL informative | film at $N\cdot V$ once per hit (as the Sample Renderer); reflectance clamped to 1; the extension's GLSL | if the angle or range is named |
| Dispersion, [4.10](khronos_pbr_implementation.md#410-khr_materials_dispersion) (`DSP-3`, `DSP-4`) | three-channel recipe | one wavelength per path; callers call `needsWavelength`, `takeWavelength` (path tracer, `tracePhoton`); without it a caustic is white | an automated caustic render |
| Retroreflection, [4.11](khronos_pbr_implementation.md#411-khr_materials_retroreflection) | ratified; values only | lobe chosen with the forward $V$; each branch its own technique, density $q\,p$ | nothing in the values |
| Scatter, [4.12](khronos_pbr_implementation.md#412-khr_materials_scatter-draft) | draft, excludes diffuse transmission | provisional, no check; thin-walled mode rewrites lobes; both extensions accepted; zero-albedo channel has $\rho_{ss}>0$; spectral MIS in the medium | re-read when ratified, reject the pair at load |
| Composition, [3.4](khronos_pbr_implementation.md#34-makeview-what-depends-on-the-view-only)–[3.4](khronos_pbr_implementation.md#34-makeview-what-depends-on-the-view-only) (`INV-1`) | values only | the decomposition is exact; selections estimate $\mathbf F_d$ at $H=N$; $\hat k_s=\min(k_s,s_{max})$ guards the selection | nothing |

### E.4 Known gaps and open points

| Item | State |
|---|---|
| Scatter at zero albedo | A zero multiple-scattering channel still scatters at about $10^{-6}$ (0.006 at $g=0.999$). |
| `wavelengthToRgb` | The colour-matching functions behind the dispersion weight are cited as CIE 170-2:2015; neither the citation nor the fit has a published source or link. |
| Albedo tables | Baked by nvpro_core2. `KHR_materials_sheen` has no table fallback. The old reference said the GGX table needed the branch `mkl/gltf-spec-bsdf`. nvpro_core2 `main` now has commit `15d86d9` ("bake the GGX table with height-correlated Smith, clamp both tables"), so the old text is stale (checked in the sibling checkout, not by running the furnace). |
| Material preparation, path level | No check yet for volume integration (`VOL-1`, `VOL-2`), the wavelength model (`DSP-3`), the texture rules (`CORE-11` to `CORE-14`, `SPC-6`, `SH-6`, `TR-8`). |
| Rasterizer | Closed forms checked against the lobes (D.5); thin wall and second pass checked by hand (`RAS-2`, `RAS-3`, `todo`). |

---

## Appendix F. The reference algorithm

The whole BSDF in the order the code runs it, then numbers to check an implementation. Symbols are those of [section 3](khronos_pbr_implementation.md#3-the-two-calls-evaluatemis-and-sample).

### F.1 The algorithm

1. **Per hit.** Orient the frame to $V$; prepare the material (`evaluateMaterial`), set $(\eta_1,\eta_2)$ from the medium state, build the frame (`setFrame`) with the coat normal $N_c$. For dispersive volume glass take or keep a wavelength ([section 4.10](khronos_pbr_implementation.md#410-khr_materials_dispersion)). Look up the tables (`lookupAlbedos`), each only if its lobe exists: $E$ for $m>0$ or specular, $E_c$ for a coat, $E_{sh}$ for a sheen.
2. **View-only terms** (`makeView`): $k_c$, $k_s$, $b$, $k_T$, the thin films, and the selections $s_l$ ([section 3.4](khronos_pbr_implementation.md#34-makeview-what-depends-on-the-view-only)).
3. **Lobe value and density** (`lobeValue`): $H=\operatorname{normalize}(V_x+L)$; GGX lobes use $\hat f_s=D\,G_2/(4|N\cdot V_x|)$ and $p=D\,G_1(V_x)/(4|N\cdot V_x|)$. The rows are those of [section 3.4](khronos_pbr_implementation.md#34-makeview-what-depends-on-the-view-only). The btdf is zero unless $N\cdot H>0$, $V\cdot H\ge0$ and the light's microfacet cosine is $\ge0$; for $\eta_1=\eta_2$ it is a delta.
4. **Retroreflection** ([section 4.11](khronos_pbr_implementation.md#411-khr_materials_retroreflection)): for ggx and diffuse with $\rho>0$ two branches, $V_0=V$, $V_1=V_r$, with probabilities $1-\rho$ and $\rho$. Only the angles inside the lobe use $V_b$; $b$, $k_T$ and the view-only terms keep $V$.
5. **Evaluation** (`evaluate`): the sum of the lobe values. With a light sample, `evaluateMis` ([section 3.5](khronos_pbr_implementation.md#35-evaluatemis)): value $\sum q\,v\,p_\ell/(p_\ell+q\,p)$, density $\sum q\,s\,p$, weight 1 for a delta light. The caller skips the shadow ray if the density is 0.
6. **Sampling** (`sample`, [section 3.6](khronos_pbr_implementation.md#36-sample)): pick the lobe from $\xi_3$ (`pickLobe`), the branch, the direction from the lobe's sampler, then $(v,p)=$ `lobeValue` at that $L$, weight $v/(s\,p)$, density $q\,p$. Absorb on a wrong-side direction, $p\le0$ or a non-finite weight. The weight is not divided by $q$ (the reported density already holds it).
7. **After the event.** A transmission through a surface with thickness above 0 toggles the medium. A wavelength taken at dispersive glass is kept only after a `kEventGlossyTransmission`.

### F.2 Worked numbers (the full BSDF with tables)

**[Ours]** Computed with a script that integrates $S$ and $W$ over GGX half vectors (midpoint rule, 1536 by 768 cells) and uses the code's fits for $E_{avg}$. They are numerical references, not copies of the baked GPU table. Setup of [section 3.2](khronos_pbr_implementation.md#32-a-guided-tour-a-red-plastic) (red plastic, $\alpha=0.25$, $N\cdot V=N\cdot L=0.6$, $H=N$); the example there has no tables.

| Quantity | Function | Value |
|---|---|---|
| $S$, $W$ at $\mu=0.6$, $r=0.5$ | the table | 0.871722, 0.010953 |
| $M(S,0.04)$ | `multiScatterFactor` | 1.005886 |
| $E(V)=E(L)$; $E_{avg}$ | `specularAlbedo` | 0.045651; 0.053496 |
| $K=(1-E(V))(1-E(L))/(1-E_{avg})$ | `diffuseLeft` | 0.962258 |
| diffuse value $K\,\mathbf c\,\mu/\pi$ | `diffuseValue` | (0.147022, 0.036756, 0.036756) |
| specular value $F_d\hat f_s M$ | `ggxValue` | 0.100907 |
| sum | `evaluate` | (0.247930, 0.137663, 0.137663) |
| selections $s_{ggx}$, $s_{diffuse}$ | `lobeSelection` | 0.049830, 0.950170 |
| mixture density $s_{ggx}p+s_{diffuse}p_{diff}$ | `evaluateMis` | 0.284428 |
| light-side MIS weights ($p_\ell=1$): specular, diffuse | `misWeight` | 0.326138, 0.839640 |
| `evaluateMis` value | `evaluateMis` | (0.156356, 0.063771, 0.063771) |
| sampled weight: diffuse $\mathbf cK/s_{diffuse}$; specular $(G_2/G_1)(F/p)M$ | `sample` | (0.810178, 0.202545, 0.202545); 0.980077 |

Without tables the diffuse is (0.145175, 0.036294, 0.036294), the specular 0.100317, and `evaluateMisCore` gives (0.154612, 0.063191, 0.063191). The Fresnel term is about 5 % at this view yet dominates the light-side variance; the MIS weight 0.33 hands two thirds of it to BSDF sampling.

**A metal, no tables.** $\mathbf c=(1,0.78,0.34)$, $m=1$: $\mathbf F_m(0.6)=(1,0.782253,0.346758)$, value $(2.01317,1.57481,0.698083)$.

**Selections.** Coat $c=1$ ($k_c=0.049830$), $k_s=0.15$, $m=0.3$, $p=0.049830$: coat 0.049830, sheen 0.142525, ggx 0.270465 (metal 0.242293 plus dielectric 0.028172), diffuse 0.537179. Sampled weights at $H=N$, no tables, $\mathbf c=(0.8,0.2,0.2)$: coat $G_2/G_1=0.974342$; ggx $(0.801559, 0.283209, 0.283209)$ with $\mathbf F_m=(0.802048,0.208192,0.208192)$; diffuse $\mathbf c$ (with the coupling, $\mathbf c K/(1-p)$).

**A coated plastic** (the plastic above under a coat of the same roughness and normal, $c=1$, $b=0.950170$): selections coat, ggx, diffuse 0.049830, 0.047347, 0.902822; values coat 0.100907, base specular 0.095879, diffuse (0.139696, 0.034924, 0.034924), sum (0.336483, 0.231711, 0.231711).

**Other components.** Snell: 30 degrees in air gives 19.47 in glass; the critical angle is 41.81. Schlick $F(0.04,1,\cos80^\circ)=0.4099$. Beer's law with $\mathbf a=(0.9,0.5,0.2)$, $d_a=1$: $\boldsymbol\sigma_t=(0.10536,0.69315,1.60944)$, $\mathbf T(2)=(0.81,0.25,0.04)$. Turquin at $E=0.8$: $M=1.25$ for $F_0=1$, $1.01$ for $F_0=0.04$.

---

## References (appendices)

References cited only here. The others are in [the main document](khronos_pbr_implementation.md#references).

**Specifications**

- Khronos Group, [glTF Sample Renderer](https://github.com/KhronosGroup/glTF-Sample-Renderer), `source/Renderer/shaders/pbr.frag` and [`ibl.glsl`](https://github.com/KhronosGroup/glTF-Sample-Renderer/blob/main/source/Renderer/shaders/ibl.glsl): the reference practice for lights and image-based lighting.

**Papers and books**

- J. Dupuy, A. Benyoub, [*Sampling Visible GGX Normals with Spherical Caps*](https://arxiv.org/abs/2306.05044), High Performance Graphics (HPG) 2023, Computer Graphics Forum 42(8), DOI [10.1111/cgf.14867](https://doi.org/10.1111/cgf.14867) (the arXiv page is the one checked).
- M. Born, E. Wolf, *Principles of Optics*, 7th edition, Cambridge University Press, 1999 (a book; no link; the Fresnel formulae for unpolarized light).
- C. Schlick, [*An Inexpensive BRDF Model for Physically-based Rendering*](https://doi.org/10.1111/1467-8659.1330233), Computer Graphics Forum 13(3), 1994 (Eurographics) (not verified).
- B. Karis, [*Real Shading in Unreal Engine 4*](https://blog.selfshadow.com/publications/s2013-shading-course/karis/s2013_pbs_epic_notes_v2.pdf), SIGGRAPH 2013 course *Physically Based Shading in Theory and Practice*, 2013.
- E. Veach, [*Robust Monte Carlo Methods for Light Transport Simulation*](https://graphics.stanford.edu/papers/veach_thesis/), PhD thesis, Stanford University, 1997 ([chapter 9, Multiple Importance Sampling](https://graphics.stanford.edu/courses/cs348b-03/papers/veach-chapter9.pdf)).
- P. Kutz, R. Habel, Y. K. Li, J. Novak, [*Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes*](https://www.jannovak.info/publications/SDTracking/SDTracking.pdf), ACM Transactions on Graphics 36(4) (SIGGRAPH 2017), DOI [10.1145/3072959.3073665](https://doi.org/10.1145/3072959.3073665) (the author's PDF is served; the DOI is not verified).

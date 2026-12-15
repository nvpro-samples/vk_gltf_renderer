# The shadow catcher

> How the infinite plane turns into an invisible ground that keeps only the scene's shadows, what
> the estimator computes, and what it does not reproduce yet.

A shadow catcher is the ground of a product shot that is not in the final image. The environment
has two jobs at once: it **lights** the scene, and it is the **backdrop** behind it. The catcher
uses it for both, and removes every trace of the ground itself — what survives is the *change* the
inserted objects make to the light that reaches it.

Turn it on with **Infinite Plane** → **Shadow Catcher** in the path tracer's settings (the
rasterizer does not have one). The plane's colour, metallic and roughness drive its **reflection**
and nothing else: the shadow itself cancels them by construction. **Catcher Reflections** beside it
turns that reflection off, which costs nothing and gives back a shadow-only catcher, exactly as it
was before the reflection existed.

## What it computes

For every camera ray that meets the catcher, the path tracer estimates the ground's direct
illumination **twice from one light sample**: once with the scene in the way, once as if the scene
were not there.

```text
weight     = sampled radiance / sampling probability * max(0, N·L)
reference += weight                       # nothing in the way
visible   += weight * shadow-ray transmission
```

Both sums are accumulated per pixel, over every sample of every frame, and only then divided:

```text
ratio  = visible / reference              # per channel
result = camera-visible background * ratio
```

Dividing the **sums** rather than averaging per-sample ratios is what makes a bright light count
for more than a dim one — a visibility test on its own cannot tell them apart. The receiver is
treated as Lambertian, so its BRDF and its albedo appear identically above and below the line and
cancel: an unoccluded catcher gives a ratio of exactly 1 and returns the background untouched,
whatever the plane's material, while a shadow carries the colour and the strength of the light it
blocks. Using the same light sample on both sides correlates the two estimates, so most of the
sampling noise cancels as well. This is an ordinary ratio estimator; see NVIDIA's
[Combining Analytic Direct Illumination and Stochastic Shadows](https://research.nvidia.com/sites/default/files/pubs/2018-05_Combining-Analytic-Direct//I3D2018_combining.pdf).

Where the catcher was lit by (almost) nothing there is no evidence of a change, so the ratio falls
back to 1 and the background passes through. The threshold is relative to the brightest channel of
the reference, so exposure does not move it.

### One paired sample is a coin toss

One paired sample makes a ratio of 0 or 1 and nothing between: that sample either reached the light
or it did not. A pixel whose single sample was blocked composes pure black on a fully opaque matte,
and on open ground that is a speck, not a shadow. An accumulated render never shows it for long —
the sums take every sample of every frame, and the matte is graded by the second frame. A frame
DLSS renders has no such history: it traces one path per pixel and the sums start over with it.

So where the frame has a single path to give, the one catcher hit pairs several light samples
instead, each with its own shadow ray, averaged into the same two words. The count is a
**specialization constant**, 1 in every other pipeline, because a second `TraceShadow` call site in
the compiled shader costs the whole launch about a tenth of its throughput whether it runs or not;
with the constant at 1 the loop is not there at all, and the accumulated render measures exactly as
it did before. `PathTracer::currentCatcherLightSamples` chooses it, and `kCatcherLightSamplesDlss`
beside it is how many a DLSS frame gets. Those shadow rays are nearly the whole cost of a catcher
sample: on an empty scene, where the catcher is most of the screen, a one-path frame measured about
2.4x the path tracer's time with them. Every other pipeline is unchanged, to the microsecond.

## What it costs, and why it is shaped this way

A ratio can only be formed once both sums are accumulated, so the sums live in a per-pixel buffer
rather than in the result image. Where they live is the whole performance story, and it was
measured rather than guessed:

- The sums **cannot ride in the path-tracer state**. Anything carried there is live across every
  `Trace()` of the bounce loop, and on a megakernel that is register and ray-stack pressure on
  every path in the launch, catcher or not. Carrying these values that way cost about **twice**
  what writing them to memory does.
- A sample on the path therefore touches **two 16-byte words** and nothing else, so
  `ShadowCatcherPixel` is four `float4`s with the sample count packed into a spare `w`.
- Everything that is needed only **once per frame** — the camera-visible background behind the
  catcher, the radiance accumulation, the compose — is done in `processPixel`, outside the sample
  loop. Evaluating the background on the path instead cost as much again as the sums themselves.

With the catcher **off** the specialization constant removes all of it and throughput is unchanged.
With it **on**, the cost of the sums is the buffer traffic: about **8%** over the same scene with a
plain infinite plane, measured headless at 1280x720, 8 spp, in the `goegap` HDR. The reflection
below costs a great deal more, and its own section says what.

## The reflection

The ratio is the ground's **diffuse** response, and that is the only one that cancels: a specular
lobe is not proportional to the same incident-light integral, so it cannot be folded into the
ratio. It is carried as a second, **additive** term instead — the path simply continues on the
ground's GGX lobe, and what it brings back lands in the pixel's radiance like any other bounce. It
is not multiplied by the ratio: a floor should show the object's reflection whether or not it also
lies in the object's shadow.

What the reflection may show is the **scene**, not the backdrop. The environment is muted for that
one segment, because an invisible ground that mirrored the sky would draw a second horizon over the
one already behind it. Light that reaches an *object* in the reflection still comes from the
environment and still counts — only the segment that leaves the ground and reaches nothing is
dropped.

The ground samples no light of its own for this lobe (its next-event estimate feeds the ratio, not
the radiance), so the reflection ray takes the whole weight of whatever it finds. A rough ground
reflecting a small bright light is therefore noisier than a mesh of the same roughness would be.

The lobe is carried by **Russian roulette** on its own weight, so the cost does follow how
reflective the ground is -- but the floor is high, and it is worth being plain about why. Measured
on the same scene as the figures above, against the same build without the reflection (~1530 us):

| ground | path trace | vs no reflection |
|---|---|---|
| **the default ground**, a fully rough dielectric (`infinitePlaneMetallic` / `infinitePlaneRoughness` in `src/resources.hpp`) | ~2195 us | +43% |
| dielectric (metallic 0, roughness 0.5) | ~2405 us | +57% |
| glossy (metallic 0, roughness 0.15) | ~2590 us | +69% |
| mirror (metallic 1, roughness 0) | ~3135 us | +105% |
| rough metal (metallic 1, roughness 1) | ~3412 us | +120% |
| any of them, **Catcher Reflections** off | ~1540 us | 0 |

The default ground is the cheapest of the ones that still reflect. Anyone who wants the shadow and
not the reflection at all turns the one checkbox off and is back at ~1540 us.

Across a metallic x roughness sweep it is **metallic** that sets the cost, because it sets the
Fresnel the roulette runs on: F0 goes from the dielectric value (`kCoreF0` in
`shaders/bsdf/bsdf_core.h.slang`) to the base colour, so a metal keeps many more rays. Roughness is
the smaller term and its sign depends on the metallic. On a dielectric, rougher
is *cheaper* (~2690 us at roughness 0 down to ~2195 at roughness 1): the sample's weight carries a
G2/G1 that falls with roughness, so the roulette keeps fewer rays. On a metal, Fresnel is already
high everywhere, so that saving is spent on divergence instead -- a wide lobe sends its rays
everywhere -- and the cost stays flat near ~3300-3460 us whatever the roughness. A fully rough
dielectric is therefore both the cheapest ground that still reflects and the default.

All of that is the **extra ray**. Sampling the lobe costs nothing worth measuring: with the sample
taken and the ray not traced, the frame is back at ~1465 us, inside the noise of the build without
it. So there is no setup to optimize away -- a reflection costs what a reflection costs.

The reason even a rough dielectric pays so much is the viewing angle. A ground plane is seen at
grazing incidence over most of the frame, Fresnel approaches 1 there, and the roulette therefore
keeps nearly every ray. The 4% figure is the head-on reflectance, and head-on is the part of a
ground plane you see least of.

Which is why the reflection is a setting rather than a given. Turning it off is not a cheaper
approximation of it: the specialization constant leaves the lobe out of the compiled shader, and
the result is bit-for-bit the catcher without it.

The matte is unchanged by it. A reflection adds light rather than hiding the backdrop, so it stays
out of alpha and composites additively over whatever is behind.

## What it shows through, and what shadows it

- The **camera-visible background**, not the lighting environment. They differ for a solid colour,
  a blurred HDR and an authored sky, and the catcher uses the field the camera would see
  (`evalCameraBackground`, shared with the primary miss so the two can never drift).
- **Every light** `sampleLights()` can reach: the environment, the punctual lights and the
  emissive geometry, each with its own sampling weight.
- Shadow rays are **bounded by the distance to the light**, so geometry *beyond* a finite light
  never shadows it.
- The catcher exists **for the camera ray alone**. Any other ray passes straight through it, so an
  invisible ground never comes back in a reflection or through glass, and never bounces light onto
  the scene.

## Alpha, and compositing

The catcher's pixels carry the shadow in the alpha channel as well, so a transparent export can be
dropped onto another backdrop: `alpha = coverage of solid surfaces + catcher coverage x shadow
density`, where the density is the luminance of `1 - ratio` and the catcher coverage is the share
of the pixel's samples that landed on the catcher, so a pixel split between an object's edge and
the ground carries each in proportion. RGB holds what the viewport shows (the background already
scaled by the ratio); alpha is the matte.

One channel cannot carry a coloured shadow, and it cannot carry an effect above 1 either. That is a
deliberate approximation, the same one the compositing renderers make — Blender's Cycles calls its
own shadow-to-alpha conversion an approximation, and Corona offers it as a mode. The colour survives
in RGB; a workflow that needs the colour composites from RGB, not from the matte.

## What the denoisers are told

A catcher pixel is not a surface, and left to the miss defaults it reaches a denoiser as sky — far
depth, the sky's motion, a zero normal, no albedo — and the shadow on it crawls and flickers,
because none of its history lines up. So the catcher fills the first-hit guides from the ground
plane it did hit (`captureFirstHit`), and counts as a solid hit for depth and motion while its
alpha stays the matte.

The albedo guide is the one a denoiser divides the image by, and the catcher's share of it is the
backdrop **without** the shadow — for DLSS as for the accumulation denoisers. A ratio in that guide
is a guide that carries the very noise it is meant to steady.

It was measured both ways, because the shadow DLSS shows is lighter than the same frame
accumulated: left out of the guide, the whole shadow sits in the colour DLSS filters, and a dark
patch on an otherwise uniform guide is what a spatial filter lifts. Put the matte in the guide and
DLSS stops lifting it — but it then preserves the matte's grain along with its shape, and a frame
of DLSS has only the few paired samples above behind it. A clean, slightly light shadow beats a
correct, pixelated one, so the guide keeps the backdrop alone.

## What this does not do yet

The estimator is **direct light only**. It does not reproduce:

- **Indirect fill.** Light that bounces off the ground, or off the objects, back into the shadow.
  Measured against a converged two-render reference (a Lambertian ground of albedo 0.8, rendered
  with and without the object, in the `goegap` HDR), the catcher removed 92% of the light in the
  umbra where the reference removed 88%: its shadows are a few percent too deep. How much too deep
  depends on an albedo the catcher deliberately does not have.
- **Effects above 1.** An object that *adds* light to the ground — a bright face bouncing into it —
  cannot raise the ratio above 1, because visibility is at most 1. The reference above reads 1.013
  just outside the contact shadow; the catcher reads 1.000.
- **The catcher in a mirror.** The catcher exists for the camera alone, so a reflection or a
  refraction of the ground shows the backdrop with no shadow in it: a mirror in the scene reflects
  the objects but not what they do to the ground. The ratio is accumulated per *screen pixel*, and
  a secondary hit on the plane is a different world point with no accumulation of its own; forming
  it from the single light sample that hit is reachable, but it collapses back to the plain
  visibility test this estimator replaced, and the ground would then be right seen directly and
  wrong seen in the mirror. Path splitting answers it properly, with one estimate per path rather
  than one per pixel.
- **A lighter shadow under DLSS.** It is stable and clean, but lighter than the accumulated
  render, for the reason above: the shadow is in the colour DLSS filters and nowhere else. The
  accumulated render is the reference for a final image.
- **A matte that spans DLSS frames.** The sums are a screen-space history with no reprojection, so
  they cannot be carried across a DLSS frame: they would stand still where the image moves, stale
  at the horizon and frozen into a pattern DLSS can no longer average away. Each DLSS frame gets
  its own matte instead, from the paired samples above, and DLSS does the temporal part. Motion
  vectors on the sums would let them be reprojected like colour.

Blender's Cycles answers all of these by splitting the camera path in two — one path with the full
scene, one that sees the catcher alone — and dividing two full transport estimates rather than two
direct-light estimates. That is the shape of the next step; the estimator here is the milestone
that gets the weighting, the light bounds and the backdrop right first.

## In the code

- `handleShadowCatcher`, `evalCameraBackground` — `shaders/pathtrace_functions.h.slang`
- `shadeInfinitePlane` (the ratio call, then the reflection lobe), `shadowCatcherRatio`, the
  accumulation and the compose in `processPixel` — `shaders/gltf_pathtrace.slang`. The muted
  segment is `PathTracerState::catcherMuteEnv`, read where the path reaches the environment;
  `PathStepResult::eBounceDone` is how the plane hands the loop a ray it made itself.
- `shaderio::ShadowCatcherPixel` — the per-pixel sums, in `shaders/shaderio.h`
- `PathTracer::updateShadowCatcherBuffer`, `PathTracer::currentShadowCatcher`,
  `PathTracer::currentCatcherLightSamples` —
  `src/renderer_pathtracer.cpp`. The catcher is a pipeline **specialization constant**
  (`USE_SHADOW_CATCHER`) with three states -- off, the shadow alone, the shadow and the reflection
  -- so turning it on rebuilds the pipeline once, a catcher without reflections never compiles the
  extra ray, and turning it off altogether leaves no per-pixel state and no buffer behind.

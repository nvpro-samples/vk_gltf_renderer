# The path tracer, step by step

This document follows the path tracer's shader, [`shaders/gltf_pathtrace.slang`](../shaders/gltf_pathtrace.slang),
from the pixel entry point through the bounce loop. Each chapter explains one step: what the code does, why we
chose it, and where to read it. Read the shader and this document side by side.

## Who this is for

You know some programming and some 3D graphics. You do not need to know ray tracing. Each idea comes in small steps,
and pictures explain the main ideas before the code uses them.

A few graphics terms come up later. In one line each (the [implementation guide](khronos_pbr_implementation.md) has the details):

- **BSDF**: how a surface scatters light: how much of the light from one direction leaves toward another.
- **Solid angle**: the size of a patch of directions, seen from a point. Like area, but for directions.
- **Microfacet, GGX**: a rough surface is modeled as many tiny mirrors. GGX is the usual shape of how their tilts are spread; rougher means a wider spread.
- **Half vector**: the direction halfway between the view and the light. A tiny mirror sends light from the light to the camera only if it faces this direction.
- **Fresnel**: the share of light that reflects like a mirror. For most non-metals it is small when you look straight at the surface and grows toward 1 at grazing angles.
- **Alias table**: a lookup table that picks one item (a light, a texel of the sky) with a chance proportional to its weight, in constant time.

## What this document is not

- **Not the maths.** The formulas, their derivations and the numbers that check them are in
  [the implementation guide](khronos_pbr_implementation.md). This document links to it and does not repeat it. The
  one exception: chapters [12](#121-a-worked-example-the-core-material) and [13](#136-a-worked-example-the-core-material)
  compute the base glTF material (metallic-roughness) by hand, so you can see what the code does. The extensions are
  only in the guide.
- **Not a catalogue of materials.** This document follows the *code*. Some figures are shared with the guide: the
  files with an `S` number in `images/khronos_pbr/`.
- **Not a list of values.** Constants, flags and settings live in the code. When this document needs one, it gives
  its name, so you can grep it. The code is always right; if this text disagrees, the text is wrong.

Each chapter ends with an **In the code** line: the functions and files to read next.

**First read.** Follow chapters 1 to 14. Skip the worked examples in 12.1 and 13.6 until you want to check the
numbers. Chapters 15 to 17 cover extra paths. Keep the glossary open for new words.

To follow one surface hit in the code, start at `pathTraceOneBounce` and use chapters 5 to 14 as a map. One detail:
the volume check runs before the emission ([chapter 15](#15-volumes-inside-glass-and-fog)).

## Contents

1. [The big picture](#1-the-big-picture)
2. [`processPixel`: one thread, one pixel](#2-processpixel-one-thread-one-pixel)
3. [`samplePixel`: from a pixel to a ray](#3-samplepixel-from-a-pixel-to-a-ray)
4. [`pathTrace`: the loop](#4-pathtrace-the-loop)
5. [Tracing a ray: the payload round trip](#5-tracing-a-ray-the-payload-round-trip)
6. [`HitState`: from three numbers to a full hit](#6-hitstate-from-three-numbers-to-a-full-hit)
7. [A miss: the environment, and a first look at MIS](#7-a-miss-the-environment-and-a-first-look-at-mis)
8. [The material at the hit](#8-the-material-at-the-hit)
9. [`makeView`: preparing the surface for this view](#9-makeview-preparing-the-surface-for-this-view)
10. [Choosing a light: `sampleLights`](#10-choosing-a-light-samplelights)
11. [The lobes, and how they stack](#11-the-lobes-and-how-they-stack)
12. [Evaluation: `bsdf::evaluateMis`](#12-evaluation-bsdfevaluatemis)
13. [Sampling: `bsdf::sample`](#13-sampling-bsdfsample)
14. [Moving on: the next ray and the shadow ray](#14-moving-on-the-next-ray-and-the-shadow-ray)
15. [Volumes: inside glass and fog](#15-volumes-inside-glass-and-fog)
16. [Aerial perspective: the air between the camera and the hit](#16-aerial-perspective-the-air-between-the-camera-and-the-hit)
17. [Other branches of the bounce](#17-other-branches-of-the-bounce)
18. [Glossary](#18-glossary)

---

---

## 1. The big picture

A camera records light that arrives at it. A path tracer works the other way around. It starts at the
camera and follows a ray *backwards* into the scene, so it only spends work on light that can reach
the image. At each surface the ray hits, it asks two questions:

- **How much light arrives here directly from a light?** It sends a **shadow ray** to one light (or the sky).
- **Where does the other light come from?** It picks a new direction, and the ray **bounces** that way.

The chain of bounces is a **path**. One path gives one
noisy guess of the pixel's color. Averaging many paths reduces the noise. A few deliberate choices trade a little
accuracy for less noise: a depth limit, a rule that keeps a path from getting sharper after a rough bounce
([chapter 8](#8-the-material-at-the-hit)) and a firefly clamp ([chapter 3](#33-the-firefly-clamp)).

![S01: a camera ray hits a red ball, connects to a lamp, and bounces up to the sky; warm arrows show the light travelling back to the camera.](images/khronos_pbr/S01_one_camera_path.svg)

### 1.1 Four ideas to know first

- **A random guess that averages out.** We cannot add up every light path, so we pick one at
  random and compute its light. To keep the average correct, we divide by the **pdf** (probability density:
  how likely we were to pick that direction, per unit of solid angle). Picking more often where the light is strong, called
  **importance sampling**, gives less noise ([13.2](#132-what-a-pdf-is)).
- **Throughput.** Along a path we keep a running color: what each bounce has done to the light so far.
  Each bounce multiplies it by the surface color and divides it by the pdf, so it can exceed 1.
- **Two ways to find a light, and MIS.** A bounce ray can hit a light by chance, or we can ask a light
  directly with a shadow ray (**next-event estimation**). Asking is better for small bright lights; bouncing is
  better for large or glossy cases. Using both would count the light twice, so
  **multiple importance sampling (MIS)** weights each technique by how likely it was to find that
  light (its pdf). The two weights add up to 1 ([7.2](#72-the-same-light-found-two-ways)).
- **Delta cases (`DIRAC`).** A point light has no size, and a perfect mirror has exactly one direction.
  A random bounce can never hit a point light, so it must be asked directly. A mirror has
  no spread to sample, so the code marks these with a special pdf value, `DIRAC`, instead of a number.

### 1.2 One bounce, in plain words

At every hit, the loop does the same six things:

1. Trace the ray and find the closest hit.
2. Build the surface there: position, normals, material (its **BSDF** says how it scatters light).
3. Pick one light and ask for its light, weighted by MIS.
4. Pick a new direction from the material, and update the throughput.
5. Trace the shadow ray to the light from step 3. If it is clear, add that light to the pixel.
6. Play **Russian roulette**: sometimes stop the path early, which saves work without changing the average.

In the code, step 5 runs right after the bounce code returns, not inside it ([chapter 14](#14-moving-on-the-next-ray-and-the-shadow-ray)).

The chapters that follow walk through these functions from the outside in:

```mermaid
flowchart TD
  entry["computeMain or rgenMain<br/>one GPU thread per pixel"] --> pp["processPixel<br/>seed, jitter, average, write"]
  pp --> sp["samplePixel<br/>camera ray, clamp fireflies"]
  sp --> pt["pathTrace<br/>the loop over bounces"]
  pt --> ob["pathTraceOneBounce<br/>trace, shade, next ray"]
  pt --> sh["TraceShadow<br/>the shadow ray of this bounce"]
  ob --> tr["raytracer.Trace"]
  ob --> mat["evaluateMaterial, makeView"]
  ob --> lights["sampleLights"]
  ob --> mis["bsdf::evaluateMis"]
  ob --> smp["bsdf::sample"]
```

Two **entry points** do the same work: `computeMain` (a compute shader using **ray queries**) and `rgenMain`
(a ray generation shader). Both call `processPixel`.
[Chapter 5](#5-tracing-a-ray-the-payload-round-trip) shows how `IRaytracer` hides the difference.

> **In the code:** `computeMain`, `processPixel` in `shaders/gltf_pathtrace.slang`;
> `IRaytracer` in `shaders/raytracer_interface.h.slang`.

---

## 2. `processPixel`: one thread, one pixel

The GPU runs one thread per pixel. Each frame it calls `processPixel`, which gets a few samples of the pixel, averages them, and adds the result to what earlier frames found.

### 2.1 A random seed

A path tracer needs many random numbers (where to aim, which light, which bounce). They come from `rand(seed)`, which updates the **seed** on each draw. Each pixel starts with its own seed, hashed (`xxhash32`) from its position, the frame number and a user seed (`ptSeed`), so every pixel and frame gets a different random stream.

### 2.2 Where in the pixel: the jitter

If every ray went through the pixel center, edges would look like stairs. So each ray goes through a slightly different spot, the **jitter**. `gaussianSubpixelJitter` picks it around the center; spots near the center are more likely (`ANTIALIASING_STANDARD_DEVIATION`).

![W01: a pixel with random spots around its center, and a block of pixels sharing one offset per frame for DLSS.](images/pathtracer/W01_pixel_jitter.svg)

DLSS (see [denoising.md](denoising.md)) asks for the same offset in every pixel, so with DLSS the first sample of a frame uses it (`frameInfo.jitter`); later samples use the Gaussian one.

### 2.3 A few samples, then the average

The host sets `numSamples` per frame. `processPixel` calls `samplePixel` that many times, each with a new jitter, and averages the colors.

### 2.4 Writing the image: the running average

One frame is noisy. The image improves because each frame is added to the earlier ones. The result image (`outImages[eResultImage]`) holds the average of every sample so far:

- First frame (`totalSamples` is 0), or DLSS on (it keeps its own history): the new value **replaces** the old one.
- Otherwise the old average and the new samples are mixed, weighted by their sample counts (`totalSamples`, `numSamples`).

![S03: the running average of six pixels settles toward the true value as samples grow.](images/khronos_pbr/S03_running_average.svg)

When the camera or the scene changes, the host resets the count.

### 2.5 Other outputs

It also writes the object ID and first-hit depth for picking (first frame), and denoiser guides (albedo, normal, DLSS motion); see [denoising.md](denoising.md).

> **In the code:** `processPixel`, `gaussianSubpixelJitter` in `shaders/gltf_pathtrace.slang`.

---

## 3. `samplePixel`: from a pixel to a ray

`samplePixel` makes one camera ray, gives it to `pathTrace`, and cleans the answer (the firefly clamp, then the caustic light).

### 3.1 The camera ray

A **ray** is an **origin** and a **direction**. The camera ray starts at the camera and goes through a
random (jittered) spot in the pixel, from `gaussianSubpixelJitter`. This is the antialiasing.

![S05: a camera, an image plane and four rays through one pixel; right, the pixel with six jittered sample positions.](images/khronos_pbr/S05_camera_rays.svg)

`getRay` turns the pixel position into a screen position from −1 to 1, then undoes the camera's
projection and placement (the inverse projection and view matrices). The result is a world-space ray.
Orthographic cameras have parallel rays.

### 3.2 Depth of field

Objects at the **focal distance** are sharp, others blurred, as with a real lens. We copy this:

1. It finds the in-focus point: where the ray reaches the focal distance.
2. It moves the ray's origin to a random point on the lens, a disk facing the camera. The
   **aperture** setting sets the lens size (bigger means more blur).
3. It aims the ray from that new origin at the point in focus.

![W02: four rays from random lens points meet at one focus point and cross a red object at four different heights, so it is blurred.](images/pathtracer/W02_depth_of_field.svg)

Rays meet at the focus point, so it stays sharp. Anything else is hit from different directions,
and averaging blurs it. Aperture 0 means no blur. Orthographic cameras skip this step.

### 3.3 The firefly clamp

A **firefly** is a pixel that is far too bright. It comes from a rare path with a huge value, for
example one that by luck hits a tiny, very bright light. The average is still correct, but it can take thousands of frames to fade.

![W07: twelve samples of one pixel, one at 9 cut down to the dashed threshold.](images/pathtracer/W07_firefly_clamp.svg)

The **clamp** caps one sample's brightness at `fireflyClampThreshold`. It takes the mean of R, G and
B; if that is above the threshold, it scales all three down together, so the color stays the same.
A threshold of 0 (or less) turns the clamp off.

The trade: the clamp removes real light, so very bright highlights get slightly darker, but noise
drops a lot. The right value depends on the scene, so the default is **Auto**
(`ptFireflyClamp` = -1): the app sizes the threshold to the environment and the lights, and
refreshes it when they change. The user can also type a value (**User**) or turn the clamp **Off**.
With caustics on, the photon map's light is added after the clamp, so caustic peaks are not dimmed.

> **In the code:** `samplePixel` in `shaders/gltf_pathtrace.slang`; `getRay` in `shaders/camera_ray.h.slang`.

---


---

## 4. `pathTrace`: the loop

`pathTrace` follows one path from the camera ray to its end. One turn of the loop is one bounce. The hard work is done by `pathTraceOneBounce` (chapters 5 to 14).

### 4.1 What the path remembers: `PathTracerState`

The loop keeps a small structure, `PathTracerState` (`pt` in the code). The main fields:

| Field | What it holds |
|---|---|
| `radiance` | The light found so far: the pixel's color. |
| `throughput` | The weight applied to light found *from now on* (below). |
| `lastSamplePdf` | How likely the last bounce direction was. MIS needs it ([chapter 7](#7-a-miss-the-environment-and-a-first-look-at-mis)). |
| `surfaceDepth` | How many surfaces the path has bounced on. |

Fewer fields means fewer registers per thread, so more threads run at once.

### 4.2 Throughput: what is left of the light

A red wall sends on more red light than green or blue. The **throughput** tracks how the bounces so far change the light that will reach the camera. It starts at 1. Each bounce multiplies it by the surface response divided by the pdf of the chosen direction ([1.1](#11-four-ideas-to-know-first)). A pdf below 1 can push the weight above 1.

![S23: red, green and blue throughput start at 1, drop to 0.8, 0.2, 0.2 after a red paint, then fall a little after each gray bounce.](images/khronos_pbr/S23_throughput.svg)

When the path finds light, it adds `throughput × light` to `radiance`.

### 4.3 One turn of the loop

```mermaid
flowchart TD
  start(["surfaceDepth less than maxDepth"]) --> bounce["pathTraceOneBounce"]
  bounce -->|eBreak| stop(["end of the path"])
  bounce -->|eVolumeContinue| start
  bounce -->|eBounceDone| rr
  bounce -->|eSurfaceHit| shadow{"nextEventValid?"}
  shadow -->|yes| trace["TraceShadow<br/>radiance += contribution × visibility"]
  shadow -->|no| rr
  trace --> rr{"Russian roulette<br/>after RR_MIN_DEPTH"}
  rr -->|stop| stop
  rr -->|continue| inc["surfaceDepth + 1"] --> start
```

Each turn does four things:

1. **`pathTraceOneBounce`** traces the ray, shades the hit, and chooses the next ray.
2. **The shadow ray.** If the bounce picked a light, `pathTrace` checks the way is clear and adds the light ([chapter 14](#14-moving-on-the-next-ray-and-the-shadow-ray)).
3. **Russian roulette** may stop the path (below).
4. **`surfaceDepth`** goes up by one. The loop runs `maxDepth` bounces at most.

### 4.4 How a bounce tells the loop what to do: `PathStepResult`

`pathTraceOneBounce` returns a `PathStepResult`:

- **`eSurfaceHit`**: a normal bounce. Shadow ray, roulette, next turn.
- **`eBreak`**: the path is finished (sky, unlit surface, shadow-catcher shadow, and so on).
- **`eVolumeContinue`**: the ray scattered inside a medium ([chapter 15](#15-volumes-inside-glass-and-fog)). No surface bounce is counted.
- **`eBounceDone`**: the step made the next ray itself and wants no shadow ray -- the shadow catcher's reflection does ([chapter 17](#17-other-branches-of-the-bounce)). Roulette and the depth count still apply, as for any bounce.

An **absorbed** sample is not an `eBreak`: it returns `eSurfaceHit`, so the shadow ray for the sampled light is still traced, and it sets `surfaceDepth` to `maxDepth` ([chapter 13](#134-absorbed-rays)).

### 4.5 Russian roulette

After many bounces the throughput is small. Such a path costs as much to trace as a bright one but changes the pixel very little. So once `surfaceDepth` reaches `RR_MIN_DEPTH` (the fourth surface hit, since the first is bounce 0), the loop rolls a die:

- The chance to continue is the brightest channel of the throughput plus `RR_PCONT_FLOOR`, capped at `RR_PCONT_CAP`.
- If the path loses, it stops.
- If it wins, its throughput is **divided** by the chance.

![S27: with continue probability 0.5, half the paths carry 0 and half carry 2; with 0.72, 28 percent carry 0 and 72 percent carry 1.39; both average 1.](images/khronos_pbr/S27_roulette.svg)

A dim path often stops, so work is saved. A survivor speaks for the paths that stopped: with a chance of 0.5, half stop and the other half carry twice as much, so the average is the same. The game changes the cost, not the result. Light already added to `radiance` is kept.

### 4.6 After the loop

- **Aerial perspective** adds the haze between the camera and the first hit ([chapter 16](#16-aerial-perspective-the-air-between-the-camera-and-the-hit)).
- `packSampleResult` puts the color and denoiser data into a `SampleResult` for `samplePixel`.

> **In the code:** `pathTrace` in `shaders/gltf_pathtrace.slang`; `PathStepResult` in `shaders/pathtrace_functions.h.slang`.

---

## 5. Tracing a ray: the payload round trip

`pathTraceOneBounce` first traces the ray: `raytracer.Trace(ray, payload, seed)`. The hardware finds the closest triangle the ray hits.

### 5.1 What the hardware searches: TLAS and BLAS

Testing every triangle is too slow. The scene lives in an **acceleration structure**, a tree that lets the hardware skip whole groups of triangles. It has two levels:

- The **BLAS** (bottom level) holds the triangles of one mesh primitive (`GltfRenderPrimitive`).
- The **TLAS** (top level) holds the **instances**. An instance places a BLAS in the world with a transform and a material (`GltfRenderNode`).

![The TLAS holds three instances (two chairs, a table); both chairs point to one chair mesh in the BLAS level, and a hit returns instance, primitive and triangle numbers.](images/pathtracer/W03_tlas_blas.svg)

Two chairs share one mesh: the triangles are stored once. The scene code builds both levels from the glTF model (see [RENDERING_ARCHITECTURE.md](RENDERING_ARCHITECTURE.md)).

### 5.2 What a hit returns: `HitPayload`

| Field | What it says |
|---|---|
| `hitT` | Distance along the ray. `INFINITE` means no hit. |
| `rnodeID` | Which instance. |
| `rprimID` | Which primitive. |
| `primitiveID` | Which triangle. |
| `bary` | Position in the triangle ([chapter 6](#6-hitstate-from-three-numbers-to-a-full-hit)). |

The payload is a local variable of `pathTraceOneBounce`. [Chapter 6](#6-hitstate-from-three-numbers-to-a-full-hit) rebuilds everything else from these few numbers.

### 5.3 Two ways to fill the payload

Vulkan offers two ways to ask for a hit. We support both:

- **Ray query:** the compute shader asks the hardware and gets the answer in place (`RayQueryRaytracer`).
- **Ray tracing pipeline:** closest-hit, miss and any-hit are small shaders the hardware runs for you (`TraditionalRaytracer`). With **shader execution reordering (SER)** the hardware regroups threads that hit similar things so they run together.

Both sit behind one interface, `IRaytracer`, so the path tracer code is the same and gets the same payload back. The user picks one in the UI. Ray query is off on AMD drivers (`m_supportRayQuery`), which use the pipeline.

### 5.4 The shadow ray uses a lighter trace

`TraceShadow` asks only "how much light passes?". It stops at the first accepted hit and skips instances that do not cast shadows. It returns a color: 0 blocked, 1 clear, a tint through transparent surfaces or volumes.

![A wall multiplies the light by 0, a thin red sheet by (0.9, 0.5, 0.5), and an absorbing glass block by less the thicker it is.](images/khronos_pbr/S20_shadow_blockers.svg)

> **In the code:** `HitPayload`, `IRaytracer` in `shaders/raytracer_interface.h.slang`.

---

## 6. `HitState`: from three numbers to a full hit

The payload holds only ids, the hit distance and two barycentrics. Shading needs the world position,
the normal and the texture coordinates. `getHitState` rebuilds them from the triangle's three
vertices and returns a `HitState` (`hit` in the code).

### 6.1 Barycentrics: mixing the three vertices

The **barycentrics** are three weights, one per vertex, that add up to 1. They say where the hit is
inside the triangle: (1, 0, 0) is vertex 0, about (⅓, ⅓, ⅓) is the middle. The hardware returns two;
the third is 1 minus the others.

![W04: each vertex weight is the area of the piece opposite it; the shading normal mixes the vertex normals.](images/pathtracer/W04_barycentrics.svg)

Every vertex value is mixed with these weights: position, normal, texture coordinates, tangent, color.
Position and normals are then moved to world space with the instance's transform.

### 6.2 Two normals (and a third later)

A **normal** is the direction straight out of a surface. `HitState` holds two:

- **`geonrm`**, the **geometric normal**: straight out of the flat triangle. It tells which side of
  the surface the ray is on (`frontFace`).
- **`nrm`**, the **shading normal**: a mix of the vertex normals, so flat triangles look smooth.

The material can tilt the shading normal with a normal map. A clearcoat has its own normal.

![S06: the geometric, shading and clearcoat normals at one hit on a flat-triangle surface.](images/khronos_pbr/S06_three_normals.svg)

Both normals must face the ray. On a back-face hit, `geonrm` is flipped toward the ray and `nrm` is
flipped to agree with it. If the reflected ray would still go under the surface, `nrm` is replaced by `geonrm`.

### 6.3 Two fields for the next rays

Both are used in [chapter 14](#14-moving-on-the-next-ray-and-the-shadow-ray):

- **`offsetDistance`**: how far a new ray starts off the surface, so rounding errors cannot make it
  hit the same triangle again.
- **`shadowPos`**: where shadow rays start, moved to avoid the shadow terminator problem on coarse
  meshes.

> **In the code:** `HitState`, `getHitState` in `shaders/get_hit.h.slang`.

---

## 7. A miss: the environment, and a first look at MIS

If `hitT` is `INFINITE`, the ray hit nothing and sees the **environment**: an HDR image of a sky, or a
sky computed from the sun's position (see [sky.md](sky.md)). Its light is added to the path, and the
path ends (`eBreak`).

### 7.1 The backplate

On the camera ray only, the background can differ from the environment's light
(`tryPrimaryMissBackplate`): a solid color, an authored sky, or a blurred HDR. It is only a backdrop and
does not light the scene.

### 7.2 The same light, found two ways

This is the idea from [1.1](#11-four-ideas-to-know-first), seen on the sky. The path can find the
environment's light in two ways:

1. **By asking.** At the previous hit, `sampleLights` may have sent a shadow ray toward the sky
   ([chapter 10](#10-choosing-a-light-samplelights)).
2. **By bouncing.** The bounce direction, chosen by the surface, may also go to the sky.

![S24: asking the light is one arrow to a panel; bouncing is a fan of rays, one of which hits it.](images/khronos_pbr/S24_two_techniques.svg)

Adding the full light from both would count the sky twice. So each way adds a **share**, and the two
shares add up to 1.

Shares come from each way's **pdf** (probability density, see [13.2](#132-what-a-pdf-is)): the way that
picks the direction more strongly gets the bigger share. This is **multiple importance sampling** (MIS)
with the *balance heuristic*:

> share of the bounce = pdf of the bounce ÷ (pdf of the bounce + pdf of asking)

A glossy surface bounces into a narrow cone, so the bounce wins. A rough surface spreads bounces wide,
so asking wins.

![S25: as the surface gets rougher, the share of asking rises and the share of the bounce falls.](images/khronos_pbr/S25_mis_weights.svg)

The path remembers `lastSamplePdf`, the pdf of the bounce that brought the ray here.
`computeEnvHitMisWeight` combines it with the pdf of asking: `envPdf`, the sky's own pdf for this
direction, times the chance that `sampleLights` picks the environment at all. It returns the bounce's share. The share of asking is applied in
[chapter 12](#12-evaluation-bsdfevaluatemis).

### 7.3 Mirrors and the camera ray: `DIRAC`

The environment has two fields. The **lighting field** lights surfaces: a baked lat-long image (or the
HDR file) without the sun, which is a separate light that `sampleLights` samples. The **background
field** is what you see: the sky evaluated per ray, sun disk included. Mirrors and the camera read it.

A perfect mirror sends light in exactly one direction, so it has no usable pdf. The code uses a marker,
`DIRAC`, instead. The camera ray also starts with `lastSamplePdf = DIRAC`. Asking could never have found
a direction after a `DIRAC` bounce, so the bounce takes the whole share (weight 1) and reads the
background field (for a sky; an HDR file has only one field). After any other bounce the ray reads the lighting field, and the sun disk is added
with its own weight (`computeSkySunHitMisWeight`). Why a mirror skips asking: see
[10.3](#103-is-it-worth-asking-nexteventvalid).

> **In the code:** `pathTraceOneBounce` (`shaders/gltf_pathtrace.slang`); `computeEnvHitMisWeight`
> (`shaders/pathtrace_functions.h.slang`).

---

## 8. The material at the hit

### 8.1 The texture footprint

A far surface must read a blurred, small version of its texture. A path tracer has no screen-space
neighbors to measure this, so it uses a **ray cone**: it starts with the angle of one pixel and
widens with distance, and each segment starts with the width reached at the hit.
`rayConeWorldFootprint` gives the width at the hit, stretched at grazing angles; texture lookups
turn it into a level of detail.

### 8.2 `evaluateMaterial`: from glTF to `bsdf::Material`

`evaluateMaterial` reads every factor and texture of the glTF material at this hit and applies the
normal map. The result is a `bsdf::Material` (`mat`): plain numbers only, no textures. Its `core`
part is the base glTF material; the other fields belong to the extensions.

**Path roughening.** The path carries the highest roughness it has met (`pt.maxRoughness`). At every
hit, the surface's roughness is raised to that value before the lights are evaluated. The reason,
from the code comment: it prevents firefly artifacts by forcing later bounces to be at least as rough.
The price is a small bias: such a reflection is blurrier than it should be. (The carried value is the GGX
`alpha`.)

### 8.3 Emission: a glowing surface

If the material glows, the code adds `throughput × emission` after attenuating the emission by any
clearcoat along the outgoing direction. Direct light samples and photons use the same coat rule.
As for the sky, a glowing triangle is also a light that `sampleLights` can pick, so the glow gets an
MIS share from `computeEmitterHitMisWeight`. On the camera ray (`DIRAC`) the share is 1. The weight
uses the emission factor, not the texture-modulated value, because the light sampler picks triangles
by the factor alone.

### 8.4 Unlit materials

`KHR_materials_unlit` ignores light. After any emission, the code adds `mat.core.baseColor` to the
radiance weighted by the path throughput, then ends the path (`eBreak`). This keeps a reflected or
transmitted unlit surface subject to the tint and attenuation along the way.

> **In the code:** `evaluateMaterial`, `bsdf::Material`, `computeEmitterHitMisWeight`.

---

## 9. `makeView`: preparing the surface for this view

The light sample of [chapter 12](#12-evaluation-bsdfevaluatemis) and the bounce of
[chapter 13](#13-sampling-bsdfsample) both ask the material about the same view direction. Much of
that work depends only on the material and the incoming ray, not on the light. `bsdf::makeView`
does it **once** per hit and stores it in a `bsdf::View`. It:

- turns the view direction (`-ray.Direction`) into the surface's own frame. If a normal map puts the
  view below the surface, the view is bent up to just above it, so the texel does not go black;
- computes the Fresnel terms (how much the surface reflects at this angle);
- computes the **share of each lobe**: how likely the sampler is to pick it
  ([chapter 11](#11-the-lobes-and-how-they-stack)).

It also takes the **directional albedos**, baked tables of how much light a rough surface reflects
in total. Our GGX model follows light off one microfacet only, so it loses light that bounces
between several; the albedos put that energy back (see the
[maths guide](khronos_pbr_implementation.md#51-multiple-scattering)).

Why now? The view needs the final material, after the normal map. Why not later? The light sample
and the bounce both use it.

> **Note:** a core-only build (`GLTF_CORE_ONLY`) skips the view and shades with the base glTF
> material (`evaluateMisCore`, `sampleCore`), to measure what the extensions cost.

> **In the code:** `makeView` in `shaders/bsdf/bsdf.h.slang`; `lookupAlbedos` in
> `shaders/bsdf/bsdf_tables.h.slang`.

---

## 10. Choosing a light: `sampleLights`

At each surface hit that reaches this step, the path tries **one** light sample: **next-event estimation**
(**NEE**, see [1.1](#11-four-ideas-to-know-first)). A bounce rarely hits a small bright light by chance,
so the path asks a light directly.

![S17: a hit point, the view direction V and the direction L to a lamp.](images/khronos_pbr/S17_light_connection.svg)

### 10.1 Which light?

Asking every light would be slow. So `sampleLights` picks one at random and divides its light by the
chance of the pick, which keeps the average right (like the roulette in [chapter 4](#45-russian-roulette)).

```mermaid
flowchart TD
  start["sampleLights"] --> a{"lights or environment?"}
  a -->|lights| b{"punctual or emissive?"}
  a -->|environment| env["a direction from the environment image<br/>bright areas more likely"]
  b -->|punctual| p["one point, spot or directional light<br/>each equally likely"]
  b -->|emissive| e["one glowing triangle<br/>brighter and bigger ones more likely"]
```

`getDirectLightingTechniqueProbabilities` sets the chances. The environment and the lights split
the picks half and half, and punctual and emissive lights split the light half again. An empty choice
gets no chance. The fixed split is on purpose (the code
says so): many emissive triangles must not dilute the sampling of punctual lights.

- **The environment** uses an **alias table** that picks bright
  parts of the image more often.
- **Emissive triangles** also use an alias table, by power (area times brightness), then a random
  point on the triangle.
- **Punctual lights** are each equally likely. A point light has no size, so a bounce can never hit it,
  and asking is the only way to get its light. With no bounce pdf to compare against, its pdf is
  marked `DIRAC` and its MIS weight is 1. The same holds for a sphere light sampled over a cone. The
  sky's sun is the exception: bounces can see its disk, so it has an ordinary pdf.

### 10.2 What it returns: `DirectLight`

| Field | Meaning |
|---|---|
| `direction` | From the hit toward the light. |
| `distance` | How far the light is. |
| `radianceOverPdf` | The light's strength divided by the chance of picking it, or 1 while emission is deferred. |
| `emitter` | Triangle index and barycentrics for deferred emission. A negative index means the weight is complete. |
| `pdf` | The pdf of this direction, for MIS (or `DIRAC`). |

It does **not** trace the shadow ray. It only chooses the light.

### 10.3 Is it worth asking? `nextEventValid`

Some samples cannot help. `bounce.nextEventValid` is true only when all of these hold:

```mermaid
flowchart LR
  a{"light above the surface,<br/>or the surface transmits?"} -->|yes| b{"pdf not 0?"}
  b -->|yes| c{"punctual light,<br/>or the material is not only mirrors?"}
  c -->|yes| ok(["nextEventValid = true"])
  a -->|no| no(["skip"])
  b -->|no| no
  c -->|no| no
```

- A light below an opaque surface cannot light it. A transmitting surface (glass) accepts both sides.
- A pdf of 0 means no light was found. After the evaluation, a BSDF pdf of 0 toward the light also
  clears the flag, and so does a light the caustics photons already carry.
- **The mirror rule.** A material made only of mirrors (`bsdf::isMirror`) skips asking an area light
  or the environment. Its BSDF is non-zero in one direction only, so a light sample almost never
  matches it. The bounce follows that direction and takes the whole MIS weight. A point light is
  still asked, since a bounce can never hit it.

> **In the code:** `sampleLights`, `DirectLight`, `getDirectLightingTechniqueProbabilities` in
> `shaders/pathtrace_functions.h.slang`; `nextEventValid` in `pathTraceOneBounce`.

---


---

## 11. The lobes, and how they stack

Before the two last questions to the material, we need its shape. How does a surface send light
around?

### 11.1 A lobe

Light that hits a surface leaves in many directions, but not equally. Plotted around the hit, the
amount sent each way makes a shape: a **lobe**.

![S10: four panels showing a diffuse, a glossy, a mirror and a transmission lobe.](images/khronos_pbr/S10_lobes.svg)

- **Diffuse**: wide and low, like matte paint.
- **Glossy**: narrow, around the mirror direction. The smoother the surface, the narrower.
- **Mirror**: one direction only. A glossy lobe with zero roughness.
- **Transmission**: below the surface, for glass and thin sheets.

### 11.2 A glTF material is several lobes on top of each other

Think of layers: a clearcoat on top, maybe a velvet sheen, then the base, which is part metal and
part dielectric (plastic, paint, glass). Each layer reflects some light and lets the rest down.

The BSDF writes this as a **sum of six lobes**: the coat, the sheen, and in the base the specular
reflection (`ggx`, used by both the metal and the dielectric part), the specular transmission
(`btdf`), the diffuse transmission (`dt`) and the diffuse reflection. Each lobe has its own shape and
its own way to pick a direction. Each also carries what the layers above it let through: a strong
coat leaves less light for the paint below.

![S35: a clearcoat over a bumpy base, each with its own normal, giving two separate highlights.](images/khronos_pbr/S35_coated_surface.svg)

A lobe whose extension is off, or whose weight is 0, adds nothing.

### 11.3 The lottery: how likely each lobe is

Each bounce needs only one new direction. So the sampler picks **one** lobe at random, with chance
roughly proportional to how much light that lobe carries at this view. It samples only that lobe and
divides the result by the pick's chance, so the average stays correct
([1.1](#11-four-ideas-to-know-first), [13.2](#132-what-a-pdf-is)). Sampling costs one lobe, not six.
Evaluation still sums all six ([chapter 12](#12-evaluation-bsdfevaluatemis)).

Why is picking one lobe still correct? Any positive shares that add up to 1 give the same average; they only
change the noise. We set the shares from what each lobe carries, so that no sampled lobe gets a huge weight.

A lobe's chance is its **share**, computed by `makeView` ([chapter 9](#9-makeview-preparing-the-surface-for-this-view))
from what each layer lets through. The diffuse reflection takes what the others leave, so the six
add up to 1.

![S22: two wheels sliced by lobe probability, for a painted ball and a lacquered velvet.](images/khronos_pbr/S22_selection_wheel.svg)

> **In the code:** `kLobe*` in `shaders/bsdf/bsdf.h.slang`; `lobeSelection`; `pickLobe` in
> `shaders/bsdf/bsdf_sample.h.slang`.

---

## 12. Evaluation: `bsdf::evaluateMis`

Now the path has a light direction from `sampleLights`. The question to the material is: **how much
of the light from that direction leaves toward the camera?**

This is **evaluation**: both directions are known (toward the camera, toward the light), and the
material answers with one color.

![S13: evaluation takes both V and L and returns one color; sampling takes only V and picks L.](images/khronos_pbr/S13_evaluation_vs_sampling.svg)

`bsdf::evaluateMis` goes through the lobes one by one. For each lobe it computes:

- the lobe's **value**: the light the lobe sends from the light direction to the camera (the cosine
  of the light angle is already inside);
- the lobe's **pdf** for the light direction;
- the **MIS weight**: the share of this light sample that the light technique may add. The bounce
  ray can find the same light, so the two techniques split it and the shares add up to 1
  ([1.1](#11-four-ideas-to-know-first), [7.2](#72-the-same-light-found-two-ways)). A point light
  cannot be hit by a bounce ray, so it gets the whole weight, 1.

It adds up `value × weight` over the lobes. The result is a `MisResult`:

| Field | Meaning |
|---|---|
| `value` | The sum over the lobes of value × MIS weight. |
| `pdf` | The pdf of the whole bounce sampler in this direction (all lobes mixed). If it is 0, the material cannot send light this way, and the path skips the shadow ray. |

**MIS works lobe by lobe.** Think of each lobe as its own pair of techniques: a light sample and a
bounce sample that picked this lobe. The light's weight against a lobe uses the pdf the sampler would
have had *for that lobe alone*, not the pdf of the mixture. So for each lobe the two weights add up
to 1, and the lobes add up to the right total. Only `MisResult.pdf` is the mixture, because the
caller wants the pdf of the whole sampler.

A smooth-mirror material (`bsdf::isMirror`) skips this step for area lights and the environment; the
reason is in [10.3](#103-is-it-worth-asking-nexteventvalid).

The light contributes `throughput × (radiance / pdf) × mis.value`, weighted by the shadow ray's
transmission. The path can compute the BSDF and MIS terms before it knows the emitted radiance.

### 12.1 A worked example: the core material

The base glTF material has **two lobes**, *diffuse* and *specular*. `evaluateMisCore` evaluates just
these two.

> **Note.** This is the small core-only build (`GLTF_CORE_ONLY`). The normal build, `evaluateMis`,
> adds the extensions and an energy correction from the albedo tables of
> [chapter 9](#9-makeview-preparing-the-surface-for-this-view), so its numbers differ slightly.

The material is a red plastic: base color (0.8, 0.2, 0.2), metallic 0, roughness 0.5. The camera looks
at the surface at 53° from the normal. The light is at 53° on the other side, exactly in the mirror
direction, with a light sample pdf of 1.

![W09: the diffuse lobe is a large round shape, the specular lobe a small bump at the mirror direction; values at the light direction are 0.145 and 0.100.](images/pathtracer/W09_core_lobes.svg)

The **diffuse lobe** is almost a circle. The **specular lobe** is a bump around the mirror direction;
the smoother the surface, the taller and narrower the bump.

**Which lobe do we pick?** The sampler ([chapter 13](#13-sampling-bsdfsample)) picks one lobe per
bounce, using the angle of view and the metallic value. `evaluateMis` needs the same chances, because
they build the mixed pdf in `MisResult.pdf`.

![W10: three balls for metallic 0, 0.5 and 1, colored by the chance to pick the diffuse or the specular lobe.](images/pathtracer/W10_who_takes_the_light.svg)

- **Angle of view (Fresnel).** `F` is the share of light reflected like a mirror. Looking straight at
  a plastic ball it is small, and at the edge it is large. Here `F` = 0.050
  ([the maths guide](khronos_pbr_implementation.md) has the formula).
- **Metallic.** A metal has no diffuse lobe. The specular pick share is `metallic + (1 − metallic) × F`, with `F` clamped to a fixed range ([13.6](#136-a-worked-example-the-core-material)).
- **Roughness.** It does not change this choice in the core sampler; it changes the *shape* of the
  specular lobe.

In the code, `coreLobes` computes the values of the two lobes and `coreSpecularShare` the chance to
pick the specular lobe ([chapter 13](#136-a-worked-example-the-core-material)). `coreLobes` uses `F`
at the angle to the **half vector** (halfway between camera and light); `coreSpecularShare` uses the
angle to the normal. Here both are 53°, so `F` is the same.

**Diffuse value:** `(1 − F) × baseColor × cos θ / π`, with `1 − F` the light that goes into the paint
and `cos θ` the light's angle factor.

- 0.95 × (0.8, 0.2, 0.2) × 0.6 / π = **(0.145, 0.036, 0.036)**
- pdf `cos θ / π` = 0.191

**Specular value:** `F × D × G ÷ (4 × cos V)`.

![W11: the three factors D, G and F, and their product 0.050 × 5.093 × 0.949 ÷ 2.4 = 0.100.](images/pathtracer/W11_specular_factors.svg)

- `D`, the share of tiny mirrors facing the half vector: 5.093.
- `G`, the share of those not hidden by their neighbours: 0.949.
- `F`: 0.050.
- `4 × cos V` converts from mirror directions to camera and light directions.
- Product: 0.050 × 5.093 × 0.949 ÷ 2.4 = **0.100**, the same for red, green and blue, so the highlight
  is white.
- pdf `D × G1(V) ÷ (4 × cos V)` = 2.07, much larger than the diffuse pdf: the lobe is narrow.

**MIS weights.** The light sample gets `light pdf ÷ (light pdf + lobe pdf)`, with each lobe's own pdf
([7.2](#72-the-same-light-found-two-ways)):

![W12: for each lobe, the light pdf of 1 against the lobe pdf; the light gets 0.84 for diffuse and 0.33 for specular.](images/pathtracer/W12_core_mis_shares.svg)

- Diffuse: 1 ÷ (1 + 0.191) = **0.840**. The wide lobe spreads its picks, so the light gets most of
  the credit.
- Specular: 1 ÷ (1 + 2.066) = **0.326**. The narrow lobe puts more picks here, so the bounce keeps
  most of the credit.

**The sum:** 0.100 × 0.326 + (0.145, 0.036, 0.036) × 0.840 = **(0.155, 0.063, 0.063)**.

This is `evalData.value` in `pathTraceOneBounce`. With `radianceOverPdf` = 1 and throughput 1, it is
the contribution. It is smaller than the plain sum of the lobes, (0.245, 0.137, 0.137): the rest goes
to the bounce rays. Formulas: [the implementation guide](khronos_pbr_implementation.md) (sections 2 and 3; [section 3](khronos_pbr_implementation.md#3-the-two-calls-evaluatemis-and-sample)
for MIS).

> **In the code:** `evaluateMis` in `shaders/bsdf/bsdf_sample.h.slang`; `evaluateMisCore` in
> `shaders/bsdf/bsdf_core.h.slang`.

---

## 13. Sampling: `bsdf::sample`

The last question to the material is: **where does the path go next?** Only the view direction is known. The material picks a new direction, with dice.

### 13.1 Evaluation and sampling are two different questions

| | Evaluation (`evaluateMis`) | Sampling (`sample`) |
|---|---|---|
| Input | both directions | the view direction only |
| Random numbers | none | three |
| Output | one color | a direction, a weight, a pdf |
| Used for | the light sample | the bounce |

### 13.2 What a pdf is

The sampler picks more often where the lobe is strong. The **pdf** (probability density function) says how concentrated the picks are around a direction (probability per unit of solid angle). A narrow glossy lobe has a high pdf near the mirror direction. A diffuse lobe has a low pdf, spread everywhere.

![S15: histograms of sampled directions over their density curves; the diffuse lobe is wide and low, the glossy lobe narrow and tall.](images/khronos_pbr/S15_sampled_directions.svg)

Favoring some directions is fine, as long as the result is divided by the pdf. A direction picked often counts less each time; a rare one counts more. On average, every direction gets its due.

![S14: darts on a strip; uniform darts give estimates that jump between 1 and 5, darts that favor the tall section give exactly 2 every time.](images/khronos_pbr/S14_darts_on_a_strip.svg)

Picks that follow the shape of the lobe give less noise. This is **importance sampling**.

### 13.3 How `sample` works

`bsdf::sample` uses its three random numbers like this:

1. One number picks a lobe (`pickLobe`, [chapter 11](#113-the-lottery-how-likely-each-lobe-is)).
2. The other two shape a direction **from that lobe**: the visible normals of GGX for glossy lobes, a cosine-weighted direction for diffuse.
3. It computes the lobe's value and pdf at that direction.

It returns a `bsdf::SampleResult`: the new direction `L`, its `pdf` (for MIS at the next hit), the kind of bounce (`event`), and the `weight`: the lobe's value ÷ (the lobe's share × its pdf). Because of this division, the result is correct whatever lobe the dice pick. The shares only decide how noisy the image is.

### 13.4 Absorbed rays

If the lobe cannot give a direction on its allowed side (for a reflection, one under the surface; for refraction, total internal reflection), if the picked lobe has selection 0, or if the weight is NaN or infinite (a zero pdf, for example), the sample is dropped: `absorbed()`, with `event` `kEventNone` and weight 0. A bad weight would poison the pixel. This is a rejected sample, not always physical absorption. The light sample already added this hit's direct light, so the path just ends.

### 13.5 Updating the path

After the sample, `pathTraceOneBounce` updates the path:

- `throughput *= weight`. This stays unbiased because the weight is value × cos ÷ (pick chance × pdf), the correction of [section 13.2](#132-what-a-pdf-is).
- `ray.Direction = L`.
- `lastSamplePdf = pdf`, for MIS at the next hit (`DIRAC` for a material that is only mirrors).

### 13.6 A worked example: the core material

The same red plastic and view (cos V = 0.6) as [section 12.1](#121-a-worked-example-the-core-material). `sampleCore` is `sample` for the core material's two lobes.

![W13: a bar split into specular chance 0.05 and diffuse chance 0.95, and sixty points on a disk lifted to the hemisphere, clustering around the normal.](images/pathtracer/W13_core_sampling.svg)

1. **Pick a lobe (`xi.z`).** Specular is picked with chance `pSpecular` (`metallic + (1 − metallic) × F`, with `F` at the normal angle clamped between `kMinSpecularShare` and 0.99): 0.050 here. The chance of the lobe picked is its **share**.
2. **Pick a direction (`xi.x`, `xi.y`).** *Diffuse:* a point on a disk (`r = √xi.x`, `φ = 2π × xi.y`), lifted to the hemisphere (`z = √(1 − xi.x)`); the pdf is exactly `cos θ / π`. *Specular:* `ggxSampleVndf` picks a mirror normal `H` the camera can see, then `L = reflect(−V, H)`. If `L` points under the surface, the sample is rejected ([section 13.4](#134-absorbed-rays)).
3. **Weight** = `value ÷ (share × pdf)`. For diffuse, the cosine terms cancel and `F` equals `pSpecular` here, so the weight is the **base color**: (0.8, 0.2, 0.2). For specular, `D` and `4 × cos V` cancel, leaving `F × G2 ÷ (G1 × pSpecular)`: 0.974 (this depends on the sampled `L`; here it is the mirror direction).
4. **pdf** is that of the lobe used: `cos θ / π` for diffuse, 0.191 at 53°, kept for [MIS](#72-the-same-light-found-two-ways).

Then `throughput *= weight`. Two diffuse bounces carry (0.8, 0.2, 0.2)² = (0.64, 0.04, 0.04): the path keeps its red.

> **In the code:** `sample` in `shaders/bsdf/bsdf_sample.h.slang`; `sampleCore`, `absorbed` in `shaders/bsdf/bsdf_core.h.slang`.

---

## 14. Moving on: the next ray and the shadow ray

The bounce has a new direction. Two rays now start from this hit: the **bounce ray** and, if
`nextEventValid`, the **shadow ray**. Both need a safe starting point.

### 14.1 The next origin: step off the surface

Floats are not exact. The computed hit position can sit a tiny bit above or below the triangle. A new
ray starting there may hit the same triangle again at distance almost 0. The result is black dots or
stripes, called **shadow acne**.

![W05: a magnified triangle with a band of rounding error; a reflected ray starts just above the band, a refracted ray just below.](images/pathtracer/W05_ray_offset.svg)

`safeOffsetRay` moves the origin out of that band along the geometric normal, toward the side the new
ray goes: up for a reflection, down for a transmission. The step is `hit.offsetDistance`. Both rays
use it.

If the bounce transmitted through a surface with thickness, the path toggles `pt.isInside`. Any
transmission event toggles it, not only refraction. A thin-walled surface, like a leaf, has thickness 0
and no inside, so it does not toggle.

If the sample was absorbed, there is no next ray. The code sets `surfaceDepth` to `maxDepth`, so the
loop ends after this turn. The shadow ray of this bounce is still traced.

### 14.2 The shadow ray: same hit, different job

![W06: a coarse faceted sphere with its smooth shape above; the shadow ray leaves from a point on the smooth shape toward a lamp, the bounce ray in a direction from bsdf::sample.](images/pathtracer/W06_bounce_vs_shadow.svg)

| | Bounce ray | Shadow ray |
|---|---|---|
| Direction | from `bsdf::sample` | toward the chosen light |
| Length | unknown: it searches | known: it stops at the light |
| Traced | at the start of the next turn | by `pathTrace`, right after this bounce |
| Origin | `hit.pos`, offset | `hit.shadowPos` if the light is in front, else `hit.pos`; offset |

`shadowPos` lies on the smooth shape that the flat triangles stand for. On a coarse sphere, a shadow
ray from the flat facet could hit the next facet and draw a jagged shadow line. From `shadowPos` it
clears it. When the light is behind the surface, the ray starts from `hit.pos` and steps to the other
side.

Because the origin moved, the code re-aims the shadow ray at the same end point on the light. Otherwise
a ray grazing a glowing triangle could hit that triangle.

### 14.3 Why the shadow ray is not traced inside the bounce

`pathTraceOneBounce` ends with the new ray set and the shadow ray prepared, then returns. `pathTrace`
traces the shadow ray, and the next loop turn traces the bounce ray. So the bounce function holds no
shadow trace. The reason, from a code comment: the actual test and its contribution are delayed to keep the
per-bounce state small.

**`BounceScratch`** carries the shadow ray and its contribution. In shaders with clearcoat, surface
lighting keeps the BSDF weight separate and waits until the shadow ray returns to shade a sampled
mesh light. This keeps the emitter's shading frame out of the receiver's BSDF evaluation. A fully
blocked sample skips that work. For a visible sample, `emittedRadiance` uses the saved triangle,
barycentrics and original outgoing direction, before the shadow ray was re-aimed. The path divides
by the original light pdf and applies the BSDF weight and shadow transmission in the usual order.

> **In the code:** `safeOffsetRay`, `BounceScratch` (`shaders/pathtrace_functions.h.slang`);
> `shadowPos` (`shaders/get_hit.h.slang`); `pt.isInside` and "Finding the shadow ray position and
> direction" in `shaders/gltf_pathtrace.slang`.

---

## 15. Volumes: inside glass and fog

Inside a glass block or a cloud of fog, the space between surfaces is filled with a **medium**, and the medium changes the light.

### 15.1 Entering and leaving

The path knows it is inside an object through `pt.isInside`. The flag is toggled each time the bounce
transmits through a solid surface ([chapter 14](#141-the-next-origin-step-off-the-surface)). On
entering, the material's medium (`KHR_materials_volume`) becomes the path's `pt.volumeMedium`.

For an uncoated, fully transmitting dielectric fog with the same index as air, the boundary
itself reflects no light, even at grazing angles. Both surface and shadow rays use
`isIndexMatchedVolume` for this decision. Crossing the boundary still changes which segments
absorb and scatter light. See [the exact conditions](khronos_pbr_implementation.md#46-khr_materials_volume).

The camera can start inside a medium (under water, say). Before rendering, `probeCameraMedium` follows
the center ray: if the first transmissive, thick surface it meets is seen from behind, the camera is
inside that object and its medium is the starting one.

Two design choices:

- **The path stores one current medium, not a stack.** Overlapping media are not tracked; that would
  need more path state.
- **Media are homogeneous.** That is the `KHR_materials_volume` model, and it gives a closed form for
  the scatter distance (15.4), so no stepping is needed.

### 15.2 Absorption: colored glass

A medium **absorbs** some light per unit of distance, some colors faster than others. The farther the
ray travels inside, the less is left (Beer's law), so thick glass looks more colored than thin glass.
The fraction left is the **transmittance**.

### 15.3 Scattering: fog, milk, wax

A medium can also **scatter** light (`KHR_materials_scatter`): the ray hits a particle and leaves in a new direction before reaching the far surface.

![S49: a ray in fog either scatters at a drawn distance t, or reaches the wall at distance s.](images/khronos_pbr/S49_volume_event.svg)

### 15.4 Where it happens in the code: `processVolumeSegment`

For a secondary ray inside a medium, the distance to the next mesh is enough to sample free flight.
If the ray scatters first, it can skip reconstructing the hit and evaluating the full material.
The path roughness clamp still includes that boundary. The shortcut therefore requires a metallic-roughness
material with constant isotropic roughness. Camera hits, pending specular guides, visualization and
scenes with the infinite plane use the original order. Each segment is processed once.

After the hit is found, `pathTraceOneBounce` calls `processVolumeSegment` with the distance to the hit:

1. Not inside a medium: nothing happens, and the bounce goes on as a normal surface hit.
2. Inside a scattering medium: draw a random distance from the closed form. The medium is colored, so
   one channel is picked to draw the distance and the result is weighted to keep every channel's own transmittance.
   - Distance **beyond** the hit: the ray reaches the surface, and the throughput is multiplied by the
     transmittance divided by the chance of getting there.
   - Distance **before** the hit: the ray scatters there. It takes a new direction from the medium's
     **phase function** and samples a light at the scatter point (`volumeScatterNEE`). The
     shadow ray starts there, inside the medium. Ray query stores the phase-weighted contribution
     and extinction in `BounceScratch` so surface and volume samples can share one shadow trace.
     The ray tracing pipeline traces the shadow immediately. Both apply volume roulette after
     direct lighting and continue without consuming a surface bounce.
3. Absorption only: no random event, just multiply by the transmittance. This tints plain colored glass.

A scatter is not a surface bounce, so `maxDepth` does not limit it. After `VOLUME_FREE_BUDGET` scatters,
Russian roulette ([chapter 4](#45-russian-roulette)) may end the path, with its own survival cap `RR_PCONT_CAP_VOLUME`.

The maths is in [the implementation guide](khronos_pbr_implementation.md).

> **In the code:** `processVolumeSegment`, `handleVolumeScatter` in `shaders/pathtrace_functions.h.slang`; `probeCameraMedium` in `shaders/gltf_pathtrace.slang`.

---

## 16. Aerial perspective: the air between the camera and the hit

Far mountains look pale and bluish: the air between you and them scatters sunlight toward you and
dims their light. This is **aerial perspective**. A camera ray that escapes into the sky needs
nothing, because the sky already contains its air. A ray that **stops at a surface** needs the air
of the segment between the camera and that surface.

`pathTrace` applies it **once**, after the loop, to the finished path color, for the first segment
only. Later bounces reach the camera through that same first segment, so one dimming plus one added
haze covers the whole path. It applies only with the physical sky (a gradient or an HDR file already has its own air). It is also skipped on a primary miss (the sky already has its air; hazing it
again would grey out the horizon), for the shadow catcher (it shows the environment, which has its
air already) and for flat debug colors.

The result is the path's color times the air's **transmittance**, plus the light the air scatters
toward the camera. Both come from **marching** the segment through the sky's atmosphere rather than
reading a precomputed table ([sky.md](sky.md)). The rasterizer applies the same effect too.

The march assumes the sun lights all the air, which is wrong inside a room or a canyon. So we trace
**one shadow ray** toward the sun from a point on the segment, picked in proportion to the sun's
share of the in-scattering. The sun's part is kept only if the ray gets through, which also makes
light shafts possible.

> **In the code:** the end of `pathTrace`; `evalAerialPerspective` in `aerial_perspective.h.slang`.

---

## 17. Other branches of the bounce

A few branches sit off the main flow, each in a function of its own.

| Branch | What it does |
|---|---|
| **Infinite plane** | A ray can hit an optional flat ground. It gets its own material, then is shaded like any surface. |
| **Shadow catcher** | In this mode the plane keeps only what the scene does to the light reaching it: a pair of direct-illumination estimates the pixel divides once they are accumulated. Catching the shadow alone, the camera ray ends there (`eBreak`); asked for the ground's reflection too (`USE_SHADOW_CATCHER == 2`), the plane samples its GGX lobe and the path goes on along it (`eBounceDone`, so no shadow ray of its own). Every other ray passes through the plane. See [shadow_catcher.md](shadow_catcher.md). |
| **First-hit capture** | On the camera ray, records the hit position and the denoiser guides. See [denoising.md](denoising.md). |
| **Debug visualization** | Most modes paint a flat color on the camera ray and end the path. Clay keeps shading. Modes: `enum Visualization` in `shaders/shaderio.h`. |
| **Wireframe** | Camera ray only. Near a triangle edge, the final pixel is blended toward red. |
| **Caustics** | Photons carry light focused by glass. When they cover a path, it skips environment, emission and light sampling, so nothing counts twice. See [caustics.md](caustics.md). |
| **Dispersion** | A path reaching dispersive glass without a wavelength picks one at random. It keeps it only if it refracts into the glass. |

> **In the code:** `shadeInfinitePlane`, `captureFirstHit`, `applyDebugVisualization` in
> `shaders/gltf_pathtrace.slang`; `handleShadowCatcher` and `evalCameraBackground` in
> `shaders/pathtrace_functions.h.slang`;
> `bsdf::takeWavelength` for dispersion.

---

## 18. Glossary

- **absorbed**: a sample that carries no light, so the path ends. See [13.4](#134-absorbed-rays).
- **alias table**: a precomputed table that picks bright lights more often. See [10.1](#101-which-light).
- **balance heuristic**: the MIS weight: a technique's pdf over the sum of both pdfs. See [7.2](#72-the-same-light-found-two-ways).
- **`DIRAC`**: the pdf marker for a perfect mirror, a point light, or the camera ray. See [7.3](#73-mirrors-and-the-camera-ray-dirac).
- **dispersion**: glass bends each color differently, so a path carries one wavelength. See [17](#17-other-branches-of-the-bounce).
- **firefly**: a very bright isolated pixel from one lucky path. See [3.3](#33-the-firefly-clamp).
- **`HitState`**: the full description of a hit: position, normals, texture coordinates. See [6](#6-hitstate-from-three-numbers-to-a-full-hit).
- **importance sampling**: picking more often where light is strong, for less noise. See [13.2](#132-what-a-pdf-is).
- **jitter**: a random shift of the camera ray inside the pixel, to smooth edges. See [2.2](#22-where-in-the-pixel-the-jitter).
- **lobe**: one part of a material, with its own shape and sampler. See [11.1](#111-a-lobe).
- **MIS**: multiple importance sampling: weights two ways of finding a light so it is not counted twice. See [7.2](#72-the-same-light-found-two-ways).
- **NEE**: next-event estimation: asking a light directly with a shadow ray. See [10](#10-choosing-a-light-samplelights).
- **path roughening**: making each surface at least as rough as the roughest earlier bounce on the path, to avoid fireflies. See [8](#8-the-material-at-the-hit).
- **payload**: the structure a trace fills with the hit (`HitPayload`). See [5.2](#52-what-a-hit-returns-hitpayload).
- **pdf**: probability density: how strongly a sampler favors a direction. See [13.2](#132-what-a-pdf-is).
- **ray cone**: a cone growing with distance, used to pick the texture detail level. See [8.1](#81-the-texture-footprint).
- **ray query**: tracing from inside a compute shader, where the code decides which hits count. See [5.3](#53-two-ways-to-fill-the-payload).
- **Russian roulette**: randomly stopping dim paths and boosting survivors. See [4.5](#45-russian-roulette).
- **SER**: shader execution reordering: threads are regrouped by what they hit. See [5.3](#53-two-ways-to-fill-the-payload).
- **shadow acne**: dark dots from a ray hitting its own starting triangle. See [14.1](#141-the-next-origin-step-off-the-surface).
- **shadow catcher**: an invisible ground plane that keeps only the cast shadows, for compositing. See [17](#17-other-branches-of-the-bounce) and [shadow_catcher.md](shadow_catcher.md).
- **shadow ray**: a ray toward a light that only asks whether the way is clear. See [14.2](#142-the-shadow-ray-same-hit-different-job).
- **throughput**: what later light is multiplied by; it can exceed 1. See [4.2](#42-throughput-what-is-left-of-the-light).
- **TLAS / BLAS**: top-level instances and bottom-level triangles of the acceleration structure. See [5.1](#51-what-the-hardware-searches-tlas-and-blas).

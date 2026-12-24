# User Guide — Vulkan glTF Renderer (Ray Tracing & PBR)

> **For users.** How to run and use the app — RTX path tracer, PBR rasterizer, AI denoisers, scene editor, camera, environment, tone mapping, and the common CLI flags. For project overview and build instructions see the [README](../README.md); for internals and the authoritative flag/enum lists, see the [Developer Guide](developer.md) and the code.

## Quick Navigation

- [Renderer Modes](#renderer)
- [Environment](#environment)
- [Tone Mapping](#tone-mapping)
- [Camera](#camera)
- [Depth-of-Field](#depth-of-field)
- [Scene Asset Editor](#scene-asset-editor)
- [Animation](#animation)
- [Debug Visualization](#debug-visualization)
- [Tools](#tools)
- [Help](#help)
- [Configuration and CLI](#configuration)
- [Troubleshooting](#troubleshooting)

## Recommended First Run

1. Launch the app and load a `.gltf`/`.glb` scene (`.obj` files are also accepted and converted to glTF on the fly; an MTL `Tf` value becomes `KHR_materials_diffuse_transmission`, for thin translucent surfaces such as curtains). USD stages are converted offline (see [USD conversion](#usd-conversion)). While a scene loads, a dialog lists each stage (reading the glTF, external files, textures, GPU upload and acceleration structures) with its time and item count; the same breakdown is written to the log when the load finishes.
2. Switch between Rasterizer and Path Tracer in the **Settings** panel.
3. Load an HDR environment or use Sun and Sky.
4. Enable a denoiser (DLSS-RR, OptiX or OIDN) in path tracing mode.
5. Save a modified scene as `.gltf` or `.glb` from the **File** menu.

---

## Renderer

The application provides two Vulkan renderer modes that share GPU resources (geometry, materials, textures, and shading code). The **Path Tracer** is the primary quality reference for ray tracing and PBR materials; the **Rasterizer** is the fast fallback preview mode. Switch at any time from the **Settings** panel.

![](images/renderers.jpg)

### Path Tracer

A Monte Carlo path tracer with global illumination, progressive accumulation, and physically based light transport. This is the primary ray tracing mode and the reference implementation for glTF PBR material accuracy.

<!-- DRIFT? images/pathtracer_settings.jpg shows the old flat Settings panel; recapture it with the tabs -->
![](images/pathtracer_settings.jpg)

The panel is one tab per concern (the progress and speed are in the status bar): **Sampling**, **Transport**, **Caustics** (beta), **Lens**, and the gear tab for what rarely changes
(Rendering Pipeline, Use SER, Optimize Shader, Texture LOD). A dot on a tab means a value in it differs
from its default; right-click the tab to reset it, or use **Reset all** under the tabs. A control that
does not apply is not shown: Performance Target appears with Auto SPP and Samples per Frame without it,
Focal Distance only with Auto Focus off. FireFly Clamp resets to Auto.

| Setting                 | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Rendering Pipeline**  | Choice between **Compute / Ray Query** (compute shader) and **Ray Tracing Pipeline** (hardware RT pipeline with SBT). Both produce identical results; Ray Query avoids pipeline overhead on some workloads.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| **Use SER**             | Enable [Shader Execution Reorder](https://developer.nvidia.com/blog/improving-ray-tracing-performance-with-shader-execution-reorder/) for the Ray Tracing pipeline. Can improve coherence on RTX 40-series GPUs.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **Optimize Shader**     | On by default. Compiles the path tracer with only the glTF features the scene uses (`--ptOptimalShader`): smaller shader, fewer registers, faster rendering, the same image. It builds in the background while the universal shader renders (the same shader for DLSS, OptiX, OIDN or none, so turning those on or off never waits either); the status next to the checkbox says when it is active, and it swaps in without restarting the accumulation. The status bar along the bottom of the window shows the same state with a dot (green: optimized; pulsing amber: the universal shader renders while the optimized one builds; grey: Optimize Shader is off; red: the optimized build failed); hover it for an explanation. Hide the bar with **View > Status Bar**. Headless, scripted and benchmark runs build it before the first frame instead. |
| **Max Depth**           | Maximum number of bounces per path.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| **FireFly Clamp**       | Scales down samples brighter than the clamp value, to remove fireflies. **Off**, **User** (the value you set; switching to it from Off or Auto starts from the Auto value) or **Auto** (the default: a value sized to the environment and lights, refreshed when they change). A clamp removes fireflies and dims bright highlights; an orange note shows when a user value is below Auto. The setting `ptFireflyClamp` is 0 for Off, a positive threshold for User and -1 for Auto. |
| **Texture LOD**         | Ray-footprint gradient scale for texture mip selection: 0 always samples mip 0, 1 uses the full physically derived LOD.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| **Shadow Transmission** | Lets shadow rays pass through transmissive surfaces (`KHR_materials_transmission`), tinted by their color and absorption, for brighter glass and colored shadows. A **biased approximation**: refraction is ignored. Off is unbiased, but caustics from small or punctual lights go missing. |
| **Caustics (beta)** | Off by default. Light tracing and a photon map for the caustics of smooth glass and polished metal, on what the camera sees directly or through glass, such as the floor of a pool (the settings are declared in `src/caustics.cpp`). See [caustics.md](caustics.md) for what it covers. |
| **Camera Medium**       | The `KHR_materials_volume` medium (fog, water, tinted glass) the camera starts in. **Auto** finds it with a probe ray from the center of the view. **On** says the camera is in a volume: a **Medium** combo lists the scene's volume materials and you pick one, whatever the ray would meet (under water, looking up at the sky). **Off** says it is in clear air; use it if the scene renders black when a volume surface, such as a windshield, is at the center of the view: an inward-wound asset makes Auto think the camera is inside it. |
| **Max Samples**         | Samples per pixel at which the renderer stops accumulating (`--ptMaxSamples`). The frame that reaches it traces only the samples still missing, so the image always ends exactly there.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| **Samples per Frame**   | Samples per pixel traced each frame (`--ptSamples`). Higher = fewer frames to reach Max Samples, but slower per frame. A frame ends early to land exactly on Max Samples and on each `--outputSamples` count.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| **Auto SPP**            | Adaptive sampling: sets the samples per frame for a target (Performance Target). Interactive, Balanced, Quality and Max Quality aim at a frame rate: after each camera move the count climbs by one per frame until the path-trace GPU time reaches the target, then holds while the view is still (it steps down if frames run over). Changing the Rendering Pipeline, Use SER or Optimize Shader (or reloading the shaders) starts the climb again, so the change in throughput shows. The status next to the checkbox says whether it is climbing or held; the Samples per Frame slider shows the count traced. Max Throughput (the headless default) searches the samples per frame that render fastest, for offline renders. See [Benchmarking](benchmarking.md).                                                                                                                                                                                                                                                                                                                                   |
| **Aperture**            | Depth-of-field lens aperture. Set to 0 for a pinhole camera (everything in focus).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| **Auto Focus**          | Automatically sets the focal distance to the camera's interest point (double-click an object to set).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| **Infinite Plane**      | Adds an infinite ground plane with optional **Shadow Catcher** mode. Catching, the plane is invisible and keeps only what the scene takes from the light reaching it, so the environment stays exactly as it was wherever nothing casts a shadow — ideal for product shots. The shadow is also written to the alpha channel, so a saved image composites onto another backdrop. While it catches, the plane's colour, roughness and metallic drive its reflection of the scene, which **Catcher Reflections** turns off when the extra ray is not worth it; see [shadow_catcher.md](shadow_catcher.md). Surface properties (color, roughness, metallic) are adjustable.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

The **status bar** along the bottom of the window (View > Status Bar) reports the active renderer; with the path tracer ([the rasterizer's](#rasterizer) is below), on the left, the accumulation as a bar with its samples per pixel (spp) out of **Max Samples** (the window title shows the same count; frames carry a varying number of samples, so samples, not frames, measure image quality), then the path-trace GPU time, the samples per frame and the throughput in MSPP/s. On the right, the denoisers that are on (the one whose image is showing in the normal text color, the others dimmed; with DLSS-RR and OptiX or OIDN together, DLSS-RR shows while the view changes), the resolution (the path tracer's, then the output's while DLSS or OptiX's Upscale 2X upscales between them), and which shader renders. Hover a figure for what it measures.

### AI-Accelerated Denoisers

![](images/denoisers.jpg)

Three denoisers are available to reduce path tracing noise while preserving detail. DLSS-RR can be
combined with OptiX or OIDN: see [Combining DLSS-RR with OptiX or OIDN](#combining-dlss-rr-with-optix-or-oidn).

#### DLSS Ray Reconstruction (DLSS-RR)

[DLSS Ray Reconstruction](https://developer.nvidia.com/rtx/dlss) provides AI denoising with strong temporal stability for ray-traced content.

![DLSS Ray Reconstruction settings and developer guide buffers](images/dlss.png)

- Enable or disable it from the denoiser activation row; the status appears next to the row label. **Loading** means the nonblocking NGX prewarm is running, **Ready** means it can be enabled without waiting for startup initialization, and **On** means it is actively denoising the current frame.
- Open the row's settings button to choose the **Input Size** (`--dlssInputSize`: Min / Optimal / Max), the resolution DLSS-RR path-traces at before upscaling to the viewport. **Optimal**, the default, is below native resolution, which is why path tracing is usually faster with DLSS-RR on than off; **Max** traces at native resolution. The panel shows the resolution in use. The DLSS Super Resolution quality (`--dlssQuality`, e.g. DLAA) does not apply to Ray Reconstruction. See [denoising.md](denoising.md#dlss-rr-input-resolution).
- Developer guide-buffer previews (albedo, normal, motion, depth, specular) live at the bottom of the panel under **Developer Guide Buffers**. Use **Rendered** to switch back to the main image.
- **Transparency** (`--dlssTransparency`) controls what the guides describe on clear glass. **Default** uses the glass surface itself. **Improved** uses the surface seen through every glass layer, which keeps content behind glass sharp while the camera moves (rough or tinted glass, and other materials, are unaffected). See [denoising.md](denoising.md#clear-glass-primary-surface-replacement).

**How to enable:** Set `USE_DLSS=ON` in CMake (enabled by default). The DLSS SDK is downloaded automatically. Requires an NVIDIA RTX 20-series or newer GPU and up-to-date drivers.

#### DLSS Neural Rendering (DLSS-NR)

DLSS-NR is a display-resolution **image enhancer** that runs on top of DLSS-RR or DLSS-SR. It
operates on the tonemapped (LDR) image and applies learned local tone and structure adjustments.
Enable it in the DLSS panel once the main DLSS feature is available. In path tracing mode, DLSS-RR
must be enabled because NR needs a denoised input.

Open the row's settings button to edit:
- **Intensity** — overall NR effect strength.
- **Local Tone** — adjusts local luminance contrast.
- **Local Structure** — sharpens or smooths local detail; most visible on high-frequency surfaces.
- **Skin Structure** — NR-specific skin-detail preservation.
- **Preset** — NR network preset (`DLSSNR.Hint.Render.Preset`); Default lets the SDK choose. Changing it recreates the feature.
- **Style (experimental)** — raw `DLSSNR.Style` value. The SDK does not document its meaning; it is not the preset.
- **Auto Mask** — let NR derive its own per-pixel mask instead of using `EXT_DLSS_NR`.
- **Mask Blend** — how `EXT_DLSS_NR` masks and Auto Mask combine when both apply (path tracer): *None* lets the
  material mask win; *Mean*, *Min* and *Max* combine the two.

**Per-material NR mask (`EXT_DLSS_NR`):** Add the `EXT_DLSS_NR` extension to any material in the
**Material Extensions** section of the Inspector to override NR strengths per object. Each channel
multiplies the corresponding global setting for pixels covered by that material:

| Channel | Global setting it scales |
|---|---|
| Intensity | Intensity |
| Local Tone | Local Tone |
| Local Structure | Local Structure |
| Global Tone | (no global slider; the SDK has no global-tone parameter) |

Default `(1, 1, 1, 1)` leaves global values unchanged. Set a channel to `0` to fully suppress
that effect on the material's pixels. This enables per-character NR tuning — for example, disabling
local structure on a background prop while keeping it on a foreground character.

> The per-material mask is written by the path tracer only. It has no effect when the rasterizer
> is active (the rasterizer falls back to the global `Use Auto Mask` setting).

**How to enable:** Requires `USE_DLSSNR=ON` in CMake plus a compatible beta NGX SDK.

#### OptiX AI Denoiser

[OptiX AI Denoiser](https://developer.nvidia.com/optix-denoiser) uses albedo and normal guide buffers to preserve detail while removing Monte Carlo noise.

![OptiX AI Denoiser settings and output preview](images/optix.png)

- Enable or disable it from the denoiser activation row; the status appears next to the row label. OptiX and OIDN are exclusive: enabling one disables the other.
- Open the row's settings button, then click **Denoise Now** to denoise the current accumulation, or enable **Auto** to trigger automatically every N samples per pixel and once more when the accumulation reaches **Max Samples**.
- **Model** selects plain denoising or **Denoise + Upscale 2X**, which path traces at half resolution and lets OptiX upscale. The raw render is then quarter-size, so **Auto** is always on in that mode.
- Use the **Rendered** / **Denoised** viewport toggle in **OptiX Output Preview** to compare the current render with the OptiX result.

**How to enable:** Set `USE_OPTIX_DENOISER=ON` in CMake (enabled by default when CUDA Toolkit is found). OptiX headers are downloaded automatically — no separate SDK install needed. Requires the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (11.0+).

#### OIDN AI Denoiser

[vk_oidn](https://github.com/nvpro-samples/vk_oidn) runs the [Intel Open Image Denoise](https://github.com/RenderKit/oidn) networks with Vulkan compute shaders, using the tensor cores when the GPU exposes `VK_KHR_cooperative_matrix`. It needs no CUDA: the denoising is recorded in the same command buffer as the rendering, so the result has no frame of delay.

- Enable or disable it from the denoiser activation row; the status appears next to the row label. OptiX and OIDN are exclusive: enabling one disables the other.
- Open the row's settings button, then click **Denoise Now** to denoise the current accumulation, or enable **Auto** to trigger automatically every N samples per pixel and once more when the accumulation reaches **Max Samples**, so the final image is always denoised. An **Interval** of 1 denoises every frame, which keeps the image clean while moving the camera.
- **Quality** selects the network size: *Fast* is almost twice as fast as *High*.
- **Guides** selects the guide images given to the network: the color only, with the albedo, or with the albedo and the normal. The path tracer accumulates the guides like the color.
- The settings show the selected network, whether tensor cores are used, the denoiser memory, and the GPU time of the last automatic denoise (also in the Profiler window as *OIDN denoiser*).
- Use the **Rendered** / **Denoised** viewport toggle in **OIDN Output Preview** to compare the current render with the OIDN result; the preview also shows the accumulated albedo and normal guides.

**How to enable:** Set `USE_OIDN_DENOISER=ON` in CMake (the default). CMake downloads the prebuilt vk_oidn SDK package for Windows x64 or Linux x64; nothing else is needed.

#### Combining DLSS-RR with OptiX or OIDN

With DLSS-RR and OptiX or OIDN both on, DLSS denoises while the camera moves (and for a moment after it stops), and OptiX or OIDN takes
over from the accumulated samples. Their first images come from few samples and look
worse than DLSS's, so the image does not switch at once: it blends from DLSS's image to the denoised
one, which is shown alone from **DLSS Hand-off** samples per pixel on (`--dlssHandoffSpp`, 64 by
default; 0 switches at the first denoise). During the blend, **Auto** denoises each time the samples
per pixel double, then at its **Interval**; the hand-off needs **Auto** on. **Auto SPP** and **Samples
per Frame** set the samples of the frames after DLSS's (DLSS-RR alone traces one sample per frame). The setting appears under
the denoiser rows when both are on, with the blend's progress. See [denoising.md](denoising.md#dlss-hand-off).

### Opacity Micromap (EXT_mesh_opacity_micromap)

[Opacity Micromaps (OMM)](https://developer.nvidia.com/blog/improve-ray-tracing-performance-with-opacity-micromaps/) pre-classify each micro-triangle in alpha-tested geometry as opaque, transparent, or unknown. The ray tracer skips the any-hit shader for opaque micro-triangles, eliminating per-ray alpha evaluation on most of the surface.

This renderer loads scenes that already contain `EXT_mesh_opacity_micromap` data and binds it when building the BLAS. Bake OMMs with [gltf_omm_baker](https://github.com/nvpro-samples/gltf_omm_baker), which writes the extension into the glTF file. Using them requires `VK_KHR_opacity_micromap` (an NVIDIA RTX GPU with a recent driver); elsewhere the micromaps are skipped, with a one-line note when such a scene loads, and the image is unchanged.

The **Opacity Micromap** visualization mode (Settings → Visualization) is a debug view for alpha-tested geometry that shows where the ray tracer still pays for alpha (any-hit) shading. Each micro-triangle is outlined, and its fill color shows the subdivision level of the micromap triangle (a legend sits under the picker). A black outline with a bright fill marks a micro-triangle resolved as opaque (no alpha work); a yellow outline with a dimmed fill marks an "unknown" one that still runs the alpha shader; transparent micro-triangles are culled, so those pixels show the environment behind. Surfaces with no micromap data fall back to flat green (opaque) or yellow (unknown). The outline has a fixed width relative to the micro-triangle, so at high levels it fills the whole triangle when zoomed out. On a scene without an opacity micromap the whole alpha-tested surface reads yellow, illustrating the cost the OMM removes. Both path-tracer techniques (RayTracing and RayQuery) consult the micromap.

<img src="images/omm_bake.png" alt="Left: scene with OMM (mostly green = OMM-resolved, some yellow = unknown micro-triangles). Right: same scene without OMM (all yellow = full any-hit evaluation on every ray)." width="480">

### Rasterizer

![](images/raster_settings.jpg)

The rasterizer provides a fast PBR preview using forward rendering. It shares the same Vulkan resources as the path tracer:

- Scene geometry (vertex/index buffers)
- Material data (PBR parameters, textures)
- Shading functions (Slang shader modules)

It does not implement the full glTF PBR model and is not intended as the main material-reference implementation. It is designed as a fast navigation and fallback mode with shared scene resources.

The **status bar** (View > Status Bar) reports the raster frame. On the left, its GPU time, the frame rate, and the draws and triangles it submits (one draw per visible primitive). On the right, the DLSS-SR mode while it is on (dimmed while it starts; "DLSS-SR unsupported" with a red dot if the GPU or driver cannot run it), the transmission pass when the scene has `KHR_materials_transmission`, the wireframe overlay when it is on, and the resolution (the rasterizer's, then the output's while DLSS-SR upscales between them). Hover a figure for what it measures.

![](images/wireframe.png)

Wireframe mode can be toggled for mesh inspection.

---

## Environment

**Environment Type** picks what lights the scene and what shows behind it; hover an entry for a
description.

![The Environment panel with the physical sky selected](images/environment_panel.png)

**Reset** restores the selected type to its defaults and leaves everything else alone (other sky
types, the loaded HDR, the background color). **Windows > Reset All to Default** resets the whole
application. Scripts can use `--envResetDefaults`.

**Rotation** turns the environment about the vertical axis, in degrees (a **Plain** sky has
nothing to turn). It also sets where north is, so turning a sky moves its sun with it; see
[Sun & Time of Day](#sun--time-of-day). A tilt stored in a glTF's `rotation` is kept, and
`--envRotation x y z w` sets the full quaternion.

### Authored skies

**Plain**, **Gradient** and **Sky** come from the
[OMI_environment_sky](https://github.com/omigroup/gltf-extensions/tree/main/extensions/2.0/OMI_environment_sky)
glTF extension (**Sky** is its `physical` type). They are scene data: a scene that carries the
extension selects its own sky on load, and **Save with scene** writes the current sky back.

- **Plain** — one solid color that lights the scene and shows as the background. Black looks like
  **None** but keeps the sky in the file; pick **None** for the faster no-environment path.
- **Gradient** — bottom, horizon and top colors with a curve on each half (1.0 is linear; smaller
  values sharpen the horizon), plus a sun disk and glow.
- **Sky** — a physical atmosphere. It reddens as the sun gets low, and below the horizon it shows
  lit ground, which also bounces warm light onto the scene.

### Editing the atmosphere

**Sky** and **Gradient** each have two tabs: **Sun & Time** aims the sun, and **Physical Sky** /
**Gradient Sky** sets the look. **Preset** at the top of Physical Sky applies Earth, Mars or an alien
atmosphere; editing any value switches it to *Custom*.

The Physical Sky groups:

- **Rayleigh** — scattering by air, blue on Earth: strength, tint, and how fast it thins with height.
- **Mie** — haze, dust and smoke: strength, tint, height falloff, **Anisotropy** (how tight the glow
  around the sun is) and **Albedo** (how much it scatters rather than absorbs).
- **Ozone** — a high layer that absorbs rather than scatters: strength, height and thickness.
- **Aerial Perspective** — haze between the camera and the scene; see
  [Aerial perspective](#aerial-perspective).
- **Planet** — ground radius and albedo, atmosphere thickness, and **Observer Altitude**.
- **Sun** — **Angular Radius** (wider gives softer shadows) and **Irradiance**.

While you drag a slider the sky updates at reduced quality, and it settles when you release.

### Sky presets

**Preset → Save… / Load…** at the bottom of the Environment panel saves the current sky as a
`.sky.json` or applies one; you can also drop a `.sky.json` on the viewport. A preset stores the
whole sky plus the sun's angle; one saved without a sun leaves yours where it is. The file is plain
JSON: the same `OMI_environment_sky` entry a scene carries.

```bash
vk_gltf_renderer --scenefile scene.gltf --loadSkyPreset presets/blue_hour.sky.json
```

`--loadSkyPreset` wins over both the saved settings and the scene's own sky; `--saveSkyPreset`
writes the sky that is showing. Loading a preset can't be undone, except for the sun's move when a
scene light is the sun.

### Aerial perspective

The haze that makes distant objects pale and blue. **Sky → Aerial Perspective** sets how many metres
of air one scene unit represents: 1.0 matches glTF's metres, 0 turns it off. Small assets show
almost nothing, which is expected; raise the value for scenes modeled at a smaller scale, or raise
**Mie Scattering** for a hazier day.

The path tracer shadows the haze (sun shafts, dark interiors); the rasterizer's haze is unshadowed.

### Sky brightness

The **Sky** type is calibrated to match a typical HDR, so it works at exposure 1.0. The scene
darkens as the sun sets; that is physically correct.

### The sky's sun

A sky with a sun is lit by a directional light. **Sun Source** (under **Sun & Time of Day →
Advanced**) picks it: *Renderer* for a built-in sun, or one of the scene's directional lights. The
Inspector has the same switch on a directional light (**Sky's Sun**), and the Scene Browser shows
that light with a sun icon. The choice is undoable and saved with the file.

- Choosing an environment never edits your scene. Saving with **Save with scene** on writes the
  built-in sun as a light, so the sky stays lit in other viewers.
- Moving the sun light moves the sky, and the panel's sliders move the light, undoably.
- The sun has a size: widen **Angular Radius** (**Physical Sky → Sun**) for softer shadows.
- A gradient sky's sun is scaled to the sky's brightness; **Sun Color** sets its color and strength.
- Other directional lights stay as authored, with hard shadows. Give one a `radius` in its `extras`
  for soft ones.

### Sky in the glTF file

A `physical` sky loads as the **Sky** type with the file's scattering and ground color. What the
extension cannot describe (planet size, ozone, solar spectrum) is saved in an
`NV_environment_sky_atmosphere` block, along with the sun's angular radius; a file without one
leaves those settings as they are. Observer altitude is a viewer setting, kept in the `.ini`. A
`panorama` round-trips and loads as an HDR environment.

### Sun & Time of Day

This tab aims the one sun shared by the **Sky** and **Gradient** types.

- **Time** — drag it and the sun moves to where it really was at that moment, for the place and
  date under **Advanced → Location & Date**. The ticks under the slider mark solar midnight,
  sunrise, noon and sunset.
- **Jump To** — named moments such as sunrise, golden hour and blue hour, solved for your latitude
  and date. Moments that don't happen that day (sunrise at Tromsø in December) are greyed out.

North comes from the environment's **Rotation**. With no rotation, north is −Z and east is +X in a
Y-up scene; in a Z-up scene north is −Y.

**Advanced** holds **Sun Source**, exact **Azimuth** / **Elevation** (azimuth is a compass bearing
on that same compass: 0° north, 90° east), **Gizmo on sun light**
(selects the sun light and shows the transform gizmo; needs a scene light as the sun), and
**Location & Date**: **Now** fills today's date, time and UTC offset from this machine, then
**City**, latitude and longitude, date (type an exact `yyyy-mm-dd`, or sweep the year with **Day of
Year** right under it; both edit the same date), and **UTC Offset**. Offsets are standard time, with no
daylight saving, so adjust **UTC Offset** for a summer date.

Location, date and time are saved in the `.ini`, not in the glTF, which keeps the sun light's
direction instead. They are also command-line flags:

```bash
vk_gltf_renderer --envSystem 0 --todCity Tokyo --todDate 2026-06-21 --todHour 16.5
```

![](images/sky_1.jpg) ![](images/sky_2.jpg) ![](images/sky_3.jpg)

### HDR Environment

Lighting can come from environment maps — Radiance `.hdr` or OpenEXR `.exr`. Drag and drop one onto
the viewport, or load via **File > Load HDR Environment** (`Ctrl+Shift+O`). The format is detected
from the file's contents, so a mis-spelled extension still loads.

With **Save with scene** enabled, the environment is written into the glTF as an
`OMI_environment_sky` `panorama` and reloads with the scene — the image itself stays an external
file, referenced by a URI relative to the glTF.

![](images/hdr_1.jpg) ![](images/hdr_2.jpg) ![](images/hdr_3.jpg) ![](images/hdr_4.jpg) <br> ![](images/hdr_5.jpg) ![](images/hdr_6.jpg) ![](images/hdr_7.jpg) ![](images/hdr_8.jpg)

The environment can be **blurred** to soften reflections and lighting:

![](images/hdr_1.jpg) ![](images/hdr_blur_1.jpg) ![](images/hdr_blur_2.jpg) ![](images/hdr_blur_3.jpg)

And **rotated** — with the panel's **Orientation**, shared by every environment — to position the light source where you need it:

![](images/hdr_1.jpg) ![](images/hdr_rot_1.jpg)

### No Environment

Setting the **Environment Type** to **None** disables every environment type entirely: the scene receives no environment lighting (only its own punctual and emissive lights contribute), and unless a **Solid Color** background is enabled the backdrop is black. Prefer this over dialing HDR intensity to zero — it also skips environment importance sampling and the dome pass.

If **None** is selected while the scene has neither punctual lights nor emissive materials, nothing is lit. With no **Solid Color** background the frame is then fully black, so the viewport shows a warning banner in that case so the empty result isn't mistaken for a bug.

### Background

The background can also be a solid color. When saving as PNG, the alpha channel is preserved — useful for compositing renders over custom backgrounds.

![](images/background_1.jpg) ![](images/background_2.jpg) ![](images/background_3.png)

---

## Tone Mapping

A tone mapper is essential for converting HDR rendering output to displayable LDR images. Tone mapping is performed with a compute shader, and settings like exposure, contrast, saturation, and vignette are adjustable in real time.

![](images/tonemapper.jpg)

Supported tone mappers:

| Tone Mapper | Description |
|---|---|
| [**Filmic**](http://filmicworlds.com/blog/filmic-tonemapping-operators/) | Classic film-like response curve |
| **Uncharted 2** | Popular game tone mapper with good highlight rolloff |
| **Clip** | Simple gamma correction (linear to sRGB), no compression |
| [**ACES**](https://www.oscars.org/science-technology/sci-tech-projects/aces) | Academy Color Encoding System — the film industry standard |
| [**AgX**](https://github.com/EaryChow/AgX) | Modern filmic with excellent highlight handling |
| [**Khronos PBR**](https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/README.md#pbr-neutral-specification) | PBR Neutral — designed for faithful material appearance |

---

## Camera

Camera navigation follows the [Softimage](https://en.wikipedia.org/wiki/Softimage_(company)) default behavior. The camera always looks at a **point of interest** and orbits around it.

### Controls

**Help > Keyboard & Mouse** (or **?**) is the reference: it shows every mouse and key binding for the
current navigation mode and projection as a button-by-modifier table, generated from the bindings the
camera uses, and highlights the cell you are using as you hold modifiers and drag in the viewport.

In **Examine** mode the defaults are:

| | No modifier | Shift | Ctrl | Alt |
|---|---|---|---|---|
| **Left drag** | Orbit | Orbit the surface | Pan | Look around |
| **Middle drag** | Pan | Pan, surface follows | Pan | Pan |
| **Right drag** | Dolly | Dolly to the surface | Dolly | Dolly |
| **Wheel** | Dolly | Dolly to the surface | Dolly | Field of view |

In **Fly** and **Walk**, a plain left drag looks around and Alt+left drag orbits, and Ctrl+wheel dollies
without moving the point of interest. With an orthographic camera, dolly and field of view become zoom.
`W` `A` `S` `D` and the arrow keys move the camera while the cursor is over the viewport, five times
faster with **Shift**; with Ctrl or Alt held they are application shortcuts instead.

The **Shift** column anchors the motion on the surface under the cursor, picked as the button goes down,
instead of on the point of interest. The farther the surface, the faster the motion. Over the
environment, it falls back to the point of interest.

### Overview
![](images/cam_1.png)

### Fit Object and Fit Scene

**Fit Scene** (Ctrl+Shift+F) frames the whole scene. **Fit Object** (Ctrl+F) frames the selected node, primitive, camera or light.
A node with meshes below it, or a primitive, is fitted to the view. A camera, a light or an empty node has
no size, so the view stays where it is and turns to look at the node, which becomes the new point of
interest.

### Light and camera icons

A light or a camera has no geometry, so each one is drawn as a glyph in the viewport. The glyphs keep
the same size on screen at any distance, and their shape shows which way they point:

- **Point light:** a disc inside a ring.
- **Spot light:** a disc with its cone, opening by the light's outer cone angle.
- **Directional light:** a disc with rays and an arrow along the direction the light travels.
- **Camera:** its frustum, with a triangle above it for "up".

The disc of a light takes the light's color. The selected light or camera is drawn in orange, the others in
gray. **Click a glyph** to select its node, and **Fit Object** (Ctrl+F) brings the selection to the middle of
the view. The lightbulb button in the top row of icons, or **View > Light & Camera Icons**, shows or hides
the glyphs of all lights and cameras, and the choice is remembered. The selected one is always drawn. A scene
with very many lights draws the first few hundred of them.

### Bounding volumes (glTF 2.1)

**View > Bounding Volume of Selection** (on by default) draws the `node.boundingVolume` of the selected node, whether it was
selected in the Scene Browser or by a click in the viewport. **View > All Bounding Volumes** draws those of every node
as wireframes (box, sphere, capsule, cylinder), colored by their depth in the hierarchy: the outermost volumes first, each nested level in
another color. A volume behind geometry is drawn fainter. The choice is remembered, and the overlay is not part
of headless renders.

The **Shapes** tab of the Scene Browser's Elements lists the shapes of the file's top-level `shapes` array with their
type and the number of node volumes that use each. Selecting one shows it in the Inspector, where its type and the
parameters of that type can be edited -- a box's size, a radius, a height, a plane's extents or whether it is infinite,
the mesh a `mesh` or `convexMesh` shape uses -- with links below to the nodes that use it. A shape has no placement of
its own and is not visible geometry, so nothing of it is drawn except through a node's bounding volume, and an edit
here changes it for every node that shares it.

The Inspector's **BOUNDING VOLUME** section on a node edits its volume. A volume does not hold a shape: it names one of
the file's top-level shapes by index, so the section's first row is a link to that shape's own page. Below it are the
shape's type (box or sphere, the types glTF 2.1 supports for bounding volumes), the same parameter rows as the Shapes
tab, and the volume's translation, rotation and scale in the node's space. **Add** makes a box around the node's
content, **Recalculate** refits the shape to it (and resets the placement), **Remove** deletes the volume. Adding a
volume, or editing one whose shape other nodes share, adds an entry to the top-level `shapes` array -- which is why
editing a node's volume never changes another node's, unlike editing the shape itself in the Shapes tab. Every change
is undoable, and a drag is one step. The section is the same whether the node is selected in the list or by a click in
the viewport.

**Tools > Create Bounding Volumes** fills the whole scene in one pass: every node whose content has none gets a box
volume, the node's bounds in its own space, which also enclose the volumes of its children. Volumes already authored
are kept, and the box follows what the scene actually draws: a node repeated by `EXT_mesh_gpu_instancing` is boxed
around all of its instances, and a node placing a referenced asset around the content that asset draws, whether that
is an instance set or copied nodes. Nodes a referenced asset owns are read-only, so they are left alone -- their
content is in the box of the placing node, which you can edit and which a save keeps. The
pass is one undo step, so Ctrl+Z takes every volume it wrote back out. What it writes is part of the scene from then
on: the overlay draws it, the Inspector edits it, and a save stores it -- which makes the file glTF 2.1 (the usual
version prompt appears for a 2.0 scene). Bounds come from the meshes' bind pose, so animated or skinned content may
leave them.

### Copy / Restore / Save

![](images/cam_2.png)

- Click the **home** icon to restore the camera to its original position.
- Click the **camera+** icon to save the current view; saved cameras appear as #1, #2, etc.
- Click the **copy** icon to store camera parameters in the clipboard (JSON format).
- Click the **paste** icon to set the camera from clipboard data.
- Click a **camera number** to recall that saved view.

These saved views are **bookmarks**: they live in a `<scene name>.json` next to the executable, are never written into the glTF, and
are shared by every scene file of that name (a Save As into another folder keeps them).
When the scene has glTF cameras, a **Scene cameras** button at the top of the Camera window opens the list described below.

### Scene cameras

The glTF cameras of the scene are in **Elements > Cameras** (add, rename, delete). Double-click a camera there, or its node in the
Scene Graph, to glide the view to it. Deleting a camera deletes its node when the node only carries the camera, and otherwise just
removes the camera from the node. A scene without cameras opens on a view fitted to the scene, looking from +Z (the side a glTF asset faces) at its center; the viewer adds no camera of its own.
The Inspector's **Type** combo switches a camera between perspective and orthographic (undoable); the new projection starts from values
close to the old framing. The bookmark-plus button next to **Scene cameras** in the Camera window imports every scene camera as a bookmark (snapshots: they neither
follow later edits of the cameras nor change the scene when removed).

To add a camera to the scene, use **Create > Camera** (also in the Scene Graph context menu and the Elements toolbar). A dialog asks
for its name, then OK creates a node with a glTF camera that looks through the current view. Navigate somewhere else, select the camera and click **Set from
Current View** in the Inspector to move it. Saving never rewrites the cameras.

When you save, the current view is stored in the scene's `extras` (the same `camera::` keys a camera node uses, plus the lens), so reopening the file resumes where you stopped. It is not a
camera: it adds no node, and it takes priority over the first glTF camera as the starting view and the **home** icon.

### Navigation Modes 

![](images/cam_3.png)

| Mode | Description |
|---|---|
| **Orbit** | Rotates around the point of interest. Double-click an object to re-center. |
| **Fly** | Free movement. Use `W` `A` `S` `D` to move, mouse to look. |
| **Walk** | Like Fly, but restricted to the horizontal (X-Z) plane. |

---

## Depth-of-Field

Depth of field is available in the path tracer under **Settings → Path Tracer** (Aperture, Auto Focus, Focal Distance). Adjust aperture and focal distance for cinematic bokeh.

![](images/dof_1.jpg) ![](images/dof_2.jpg)

Use **Auto Focus** to automatically set the focal distance to the camera's interest point.

---

## Scene Asset Editor

![](images/scene_graph_ui.png)

The application includes a full **glTF scene asset editor** that allows non-destructive modifications to the loaded scene. All changes operate directly on the in-memory glTF model and can be saved back to disk as `.gltf` or `.glb`.

### Scene Browser

The **Scene Browser** panel provides two complementary tabs:

- **Scene Graph** — an interactive tree showing the full node graph with children, meshes, primitives, cameras, lights, and skins. Supports selection, expansion, drag-and-drop, and right-click context menus.
- **Elements** — an editor-grade list with one icon tab per glTF collection (Nodes, Meshes, Materials, Cameras, Lights, Textures, Images, Samplers, Animations). Each row shows the element's **glTF index (`#`)**, its name, and a few browse columns that make the list an asset-review tool — mesh **triangles**/**instances**, material **used-by** with a color swatch, image **resolution** and **reference count**, animation **duration**, and so on. Columns are click-to-sort (e.g. heaviest mesh, largest texture), there is a name **filter**, and the footer shows aggregates (total triangles, texture memory). A uniform toolbar provides **Add / Duplicate / Delete / Rename** per category; selecting a row drives the **Inspector**. Nodes also carry an inline visibility (eye) toggle. Selection stays in sync with the Scene Graph tree and the viewport.

![The Elements tab's Nodes list with a node selected, showing the synced Inspector](images/elements_list.png)

Asset-level metadata (glTF asset info, generator, copyright, `KHR_xmp_json_ld`) is shown at the top.

### Node Operations

Right-click any node in the Scene Graph tree, use the Elements tab's Nodes toolbar, or press the shortcuts:

| Operation | Shortcut | Description |
|---|---|---|
| **Add Child** | — | Create an empty child node, a Point / Directional / Spot light node, or a Camera (from the current view) under the selected node |
| **Duplicate** | `Ctrl+D` | Deep-copy the node and its entire subtree (geometry, materials, hierarchy) |
| **Delete** | `Del` | Delete the node and all descendants (undoable) |
| **Rename** | — | Inline rename for any node, mesh, or material |
| **Re-parent** | Drag & drop | Drag a node onto another to re-parent it. Drop on the Scene root to make it a root node. Cycle detection prevents invalid hierarchies. |

### Undo / Redo

All node editing operations support full undo/redo:

| Shortcut | Action |
|---|---|
| `Ctrl+Z` | Undo the last operation |
| `Ctrl+Y` | Redo the last undone operation |

The **Edit** menu also provides Undo and Redo items with a description of the action (e.g., "Undo Transform 'Cube'", "Redo Delete 'Light'").

**Supported operations:** Transform (gizmo + inspector), Material editing (PBR properties + all extensions), Light editing (type, color, intensity, range, spot angles), Rename node, Duplicate, Delete, Add Child, Add Light, Add Camera, Re-parent (drag & drop).

The undo history uses a linear model: performing a new action after an undo discards the redo stack. History is automatically cleared when loading, merging, or referencing a scene to prevent stale references.

**Current limitations:**
- Visibility toggles and scene-level transforms are not yet undoable.
- If an animation is playing, it may overwrite an undo-restored transform on the next frame — pause the animation first.

### Transform Editing

- **Inspector panel**: Edit Translation, Rotation, and Scale (TRS) numerically with precision.
- **Dimensions (m)**: Below Scale, the Inspector shows the size of the node and all its children along the node's axes, in scene units (glTF: meters). Type a size to rescale the node — with **Keep Proportions** checked (default) all three axes scale together; uncheck it to stretch one axis. Sizes come from the bind pose (skinning and morph targets are not evaluated). A mesh's own mesh-space size is shown in the mesh Inspector, with its min/max in the tooltip.
- **Transform Gizmo**: Enable via toolbar or **View → Gizmo** (`T`) for interactive translate/rotate/scale directly in the viewport.
- **Scene Transform**: A popup on the scene root applies a global transform to all root nodes — useful for reorienting imported assets (e.g., Z-up to Y-up).

### What a node carries

Selecting a node shows its Transform, then a section for each element it references: its **mesh** (closed
by default), its **camera** and its **light**. The light and camera settings are edited there, with no
click through Relationships. An element used by several nodes says so ("Used by nodes (N)") with a link to
each, since editing it changes all of them. **Relationships** only lists the structure around the node: its
parent, its skin and its children, and only what exists.

### Material Editing

![The material Inspector showing PBR fields, texture slots, and the extensions list](images/material_editor.png)

The **Inspector** panel provides full PBR material editing when a material or primitive is selected:

- Base color factor and texture, metallic, roughness, emissive (factor, strength and texture). An emissive texture lights the scene as an area light, like a flat emitter; the texture is not importance-sampled, so a high-contrast one (a thin line, a small bright area) lights noisily
- Normal map scale, occlusion strength, alpha mode and cutoff
- Double-sided toggle
- All glTF PBR material extensions: clearcoat, transmission, volume, volume scatter, sheen, specular, IOR, iridescence, anisotropy, diffuse transmission, dispersion, emissive strength, unlit, and retroreflection
- Material copy/paste via clipboard (right-click on materials)

Each extension gets its own collapsible section at the bottom of the material Inspector. A material that
doesn't carry the extension shows a single **Add** button, which attaches it with spec-default values and
expands the section; once present, the section instead shows its fields plus a **Remove** button, which
detaches the extension (and its data) from the material. Adding or removing an extension is a normal,
undoable material edit, like any field change above it.

`KHR_materials_pbrSpecularGlossiness` is a read/edit-only exception to this: a material that already
carries it shows its diffuse/specular/glossiness fields in place of the metallic-roughness ones above, but
the extension itself has no Add/Remove control — this renderer edits specular-glossiness materials it
loads, it does not author new ones.

Each texture slot shows a thumbnail of the assigned image — click it to open the full-size **image
viewer** — and offers **switch** to another existing texture (a filterable, thumbnailed picker), **load
from file** (import a new image — available even on a scene that starts with no textures), **clear**, and
a **UV transform** button. The transform button opens
a small popup for `KHR_texture_transform` (offset, rotation, scale): glTF stores the transform on the
material's texture *reference* — not the shared texture — so it is edited here per binding, and the same
texture used by two materials can carry two different transforms. The button offers **Add** when the
extension is absent, then the fields plus **Remove**. Imported images are referenced externally and copied
next to the file on save.

### Textures, Images, and Samplers

The **Elements** tab lists **Textures**, **Images**, and **Samplers** with thumbnails alongside the text
(text stays the fastest way to find one in large scenes), and selecting a row edits it in the **Inspector**.
The **Textures** list shows each texture's image resolution and sampler summary; its Inspector edits the
`{ source, sampler }` indices (matching the glTF texture object) and the referenced sampler's wrap/filter
inline. The **Samplers** list shows wrap/filter and how many textures use each; its Inspector edits the
wrap and filter modes. The per-binding UV transform is edited from the material Inspector (above). The
**Images** list reports each image's resolution and how many textures reference it — sort by resolution to
find the heaviest textures, and the footer totals the decoded texture memory. The Image Inspector opens the
full **image viewer** and can **replace from file** or **reload**; an image that no texture references can be
deleted from the toolbar (refcount-gated). Other unused resources are cleared by **Compact Scene** (`Ctrl+K`).

### Lights

The editor supports two kinds of lights, both visible in the unified **Lights** list in the Elements tab:

- **KHR_lights_punctual** — point, directional, and spot lights. Created from the node hierarchy context menu or the **Add ▾** button on the Lights element list.
- **EXT_lights_ies** — standalone photometric lights whose angular distribution comes from an IESNA LM-63 `.ies` file. These are loaded from the glTF; they do not require a `KHR_lights_punctual` companion.

**Creating KHR punctual lights:**

- Right-click any node in the hierarchy and select **Add Child → Light → Point / Directional / Spot Light**
- Right-click the Scene root and select **Add → Light → Point / Directional / Spot Light**
- Use **Add ▾** on the Elements tab's **Lights** (or **Nodes**) category

Each light is created as a new node in the scene graph. Position and orient the light by editing the node's transform (inspector or gizmo).

**Editing KHR light properties:**

When a KHR light or its node is selected, the Inspector shows:

| Property | Applies to | Description |
|---|---|---|
| **Type** | All | Switch between point, directional, and spot |
| **Color** | All | Light color (edited in sRGB, stored as linear) |
| **Intensity** | All | Brightness multiplier |
| **Range** | Point, Spot | Maximum range of the light (0 = infinite) |
| **Inner Cone Angle** | Spot | Angle of full-intensity cone (radians) |
| **Outer Cone Angle** | Spot | Angle of light falloff cone (radians) |

All light property edits are undoable.

**Deleting lights:** Deleting a light's node (`Del`) removes the light definition with it. A light that is already
unattached in the scene (for example a sun brought in by a reference file) can be deleted from the
**Elements > Lights** toolbar (undoable), or removed with **Tools > Compact Scene**. A light is deletable only
once nothing references it: the toolbar's tooltip says what still does (a node, an animation pointer, or a
behavior graph, whose pointers can address lights by index).

### IES Photometric Profiles

[EXT_lights_ies](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Vendor/EXT_lights_ies)
replaces a light's smooth falloff with the angular distribution measured from a real luminaire —
a ring downlight, a barn-door spot, a wide scatter fixture, and so on. The profile is an
IESNA LM-63 `.ies` file referenced by the glTF — either embedded as a bufferView or as an
external `.ies` URI alongside the `.gltf` file.

Different profiles produce dramatically different results on the same geometry:

| Ring + scatter | Tight beam + umbrella | X-arrow + jellyfish | Parallel beam + comet |
|---|---|---|---|
| ![](images/LightsIES_original.jpg) | ![](images/LightsIES_tightbeam_umbrella.jpg) | ![](images/LightsIES_xarrow_jellyfish.jpg) | ![](images/LightsIES_parallelbeam_comet.jpg) |

When an IES node is selected, the Inspector shows an **IES LIGHT** section with editable
**Multiplier** (brightness scale) and **Color** (linear RGB tint). Both are undoable. The
profile itself is read-only — it refers to the `.ies` file the scene was saved with.

![IES inspector panel — editable Multiplier and Color](images/LightsIES_inspector.png)

### Scene Merging

Multiple glTF files can be combined into a single scene:

- **File > Import/Merge Scene...** opens a file dialog to select a `.gltf` or `.glb` file (embeds it into the current scene, or opens it as a new scene if none is loaded)
- **Shift + Drag & Drop** a file onto the viewport to merge instead of replace
- Merged content is wrapped under a new root node, preserving both scenes' hierarchies
- To bring a merged scene to the same scale, select its new root node and type the real-world size of the object into **Dimensions (m)** (e.g. a helicopter that measures 60 units, typed as 15, gets a scale of 0.25)
- Texture count is validated against the GPU descriptor limit before merging

To keep external files as **references** (glTF 2.1 external assets) instead of embedding them,
use **File > Reference Scene...** or **Ctrl+Shift + Drag & Drop**. Referenced assets stay
read-only, repeated references share geometry, and the links are preserved on save. A referenced
file without animation, skins, lights or cameras is drawn without nodes of its own: the scene
browser lists its meshes, marked with a lock, under the referencing node, and clicking the asset in
the viewport selects the primitive you clicked, so the **Inspector** shows its mesh and material
while the gizmo still moves the whole reference. Clicking content nested deeper (a car placed by a
placed district) selects the top referencing node, so the gizmo moves the whole district; the
Inspector's **Clicked part** link then selects the primitive you clicked. A referenced file's
**material can be edited** directly: the change shows on every placement of that file, but **Save**
keeps the reference and drops it, while **Save Self-Contained** keeps it. The Elements tab marks
read-only nodes and meshes with a lock and referenced materials with a link icon. A node that
references a file shows a small open button in the Scene Graph, and the Inspector an **Open referenced glTF** button; either loads that glTF as the scene. **Copy Path to Reference** (node context menu, or right-click the Inspector button) copies its path, e.g. to open it in a second instance. Use the
context-menu **Make Editable** (Scene Graph or Elements) to break the lock: it unlocks **every
placement** of the file referenced by the top referencing node above what you clicked, not only that
subtree (their content then appears as nodes; this rebuilds the scene, so it is slow on very large
scenes), and
**File > Save Self-Contained As...** to bake references inline into a portable file. See
[External Assets](external_assets.md) for details.

### Save and Compact

- **File > Save / Save As** writes the modified scene to `.gltf` or `.glb`, including all edits (transforms, hierarchy changes, material tweaks, merged content, image copying). The file is marked glTF 2.1 only when it uses a 2.1 feature (such as external assets); otherwise it is saved as 2.0, so older viewers can open it. Files of a newer glTF 2.x open, but the parts the renderer doesn't know are not kept when you save.
- **Tools > Compact Scene** removes orphaned resources (unused meshes, materials, textures, images, accessors, buffer views, buffers) left behind by delete/merge operations and consolidates all geometry into a single buffer — reduces file size, cleans up the model, and collapses the extra buffers that editor operations (e.g. adding a primitive) leave behind. Pre-baked `EXT_mesh_opacity_micromap` data is preserved through compaction so OMM coverage survives the save/compact workflow.

### Thumbnail (glTF 2.1)

A glTF 2.1 file can name one of its images as `asset.thumbnail`, a picture that previews the asset without loading
it. The Scene Browser's **Asset Info** shows it under the generator and copyright; an image the renderer cannot read
(the format is free, so it may be one it cannot decode) shows a placeholder instead. The thumbnail is not a texture, so it
is not in the render; if a material also uses the same image, that material still shows it.

**Capture** in Asset Info makes the current viewport the thumbnail, scaled to the size next to it (the longer side,
in pixels) and encoded as WebP (the default) or PNG; both choices are remembered. The grid, gizmo and bounding volumes are in the
picture, the light and camera glyphs are not. It is one undo step, and a save writes it into the file. Because
`asset.thumbnail` is a glTF 2.1 property, that save is a glTF 2.1 file (the usual version prompt appears for a 2.0
scene). A capture replaces the file's previous thumbnail image, so capturing again never leaves a second image behind; only
when a texture references that image (as its source or as a fallback source, whether or not a material uses the texture) does
it stay, and the new capture is added next to it. (The current thumbnail itself
cannot be deleted in Elements > Images.)

### Visibility

Any node can be toggled visible/hidden from the hierarchy or the Inspector's **Visible** checkbox. Visibility propagates to children, is reflected in both renderers immediately, and can be animated (`visible` animation path, or a `KHR_animation_pointer` to the node). It is the core glTF 2.1 `node.visible` property: a loaded `KHR_node_visibility` extension is converted into it, and a save that has a hidden node declares glTF 2.1.

### Selectability & Hoverability

The Inspector's node **Node extensions** panel exposes two interaction flags:

- **Selectable** (`KHR_node_selectability`) — when unchecked, clicking the node (or any of its children) in the viewport no longer selects it. Selection instead falls through to the nearest selectable ancestor, or is cleared if none exists. This lets an author mark decorative or grouping geometry as non-pickable while still selecting the meaningful parent object.
- **Hoverable** (`KHR_node_hoverability`) — a companion flag intended for hover interactions (primarily consumed by `KHR_interactivity`). It is parsed, editable, and preserved on save.

Both flags cascade to the whole subtree (a `false` on an ancestor disables its descendants) and default to enabled. Use **Add Selectability** / **Add Hoverability** to attach the extension to a node that does not yet carry it.

### Cast Shadows

**Cast Shadows** (`NV_node_shadow_casting`, a vendor extension) sits in the same panel. When unchecked, the path tracer's shadow rays pass through the node's mesh while every other ray still sees it -- for example a glass slab or a facade pane that should not darken what is behind it. Unlike the flags above it applies to the node's own mesh only, not its children. It is undoable and preserved on save; the rasterizer draws no shadows, so it has no effect there.

### Interactivity

Scenes with a `KHR_interactivity` behavior graph run it automatically on load; see
[docs/interactivity.md](interactivity.md) for which nodes are supported. A Play/Pause button appears
in the viewport toolbar whenever the scene has a graph.

**View → Windows → Interactivity** (**F8**) has the controls: Play/Pause, **Reset** (restart with
fresh state), live stats, the current variable values, **Send Event** to fire a custom event, and
the graph's `debug/log` output.

A scene with a graph doesn't autoplay its animations, since the graph controls them, but you can
still scrub. While the graph plays, every viewport click re-selects and fires `event/onSelect`, so
buttons and levers respond to each click; pause the graph for normal click behavior.

Test scenes: [glTF-Test-Assets-Interactivity](https://github.com/KhronosGroup/glTF-Test-Assets-Interactivity)
has the Khronos samples, and the [Needle glTF Interactivity Editor](https://gltf-interactivity.needle.tools/)
authors new ones; see [docs/resources.md](resources.md).

---

## Animation

If the loaded scene contains animations, an animation strip appears along the bottom of the viewport:

![](images/animation_controls.png)

- **Play / Pause** the active animation (`Space`). The choice is remembered: after a pause, scenes
  you load next (and the next session) open paused until you press Play again
- **Step** forward one frame at a time
- **Reset** to the beginning
- Pick the **animation clip** when the scene has more than one
- Adjust **playback speed** (0 to 100x, default 1x)
- **Timeline scrubbing** — drag the slider to any time position

Supported animation types: keyframe translation/rotation/scale, skeletal skinning, morph targets, and `KHR_animation_pointer` (animated material and light properties).

## Multiple Scenes

If the glTF file contains multiple scenes, a **Multiple Scenes** section appears at the bottom of the **Settings** panel. Pick a scene to switch.

![](images/multiple_scenes.png)

## Material Variants

If the scene uses `KHR_materials_variants`, a **Material Variants** section at the top of the **Scene Browser** lists every variant name. Click one to apply it to all meshes that support it.

![](images/material_variant.png)

---

## Debug Visualization

Inspect individual material channels to diagnose shading issues:

|metallic|roughness|normal|base color|emissive|opacity|tangent|tex coord|
|---|---|---|---|---|---|---|---|
|![](images/dbg_metallic.jpg)|![](images/dbg_roughness.jpg)|![](images/dbg_normal.jpg)|![](images/dbg_base_color.jpg)|![](images/dbg_emissive.jpg)|![](images/dbg_opacity.jpg)|![](images/dbg_tangent.jpg)|![](images/dbg_tex_coord.jpg)|

Select the visualization mode from the **Visualization** combo in the **Settings** panel. The full set of modes is defined by `shaderio::Visualization` in `shaders/shaderio.h`. See also the [Opacity Micromap](#opacity-micromap-ext_mesh_opacity_micromap) section for the OMM coverage debug view.

### Isolating a texture

The modes above show the *evaluated* material (factors, vertex color and normal maps included). To check a texture on its own, click the eye button on its row in the material **Inspector**. The model then shows that texture's raw value, unlit, with its UV set and `KHR_texture_transform` applied; surfaces of other materials turn grey. Click the eye again to go back to the rendered view.

A bar over the top-left of the viewport names the isolated texture and offers **RGB or one channel at a time**. The single channels separate the data in packed textures (occlusion, roughness and metallic share one). Its close button, like the eye, returns to the rendered view. Color textures are shown as authored; data textures are shown as stored.

Isolating a texture is not one of the **Visualization** choices, since it needs a texture to show: the chosen Visualization is drawn again once the isolate is closed. Loading another scene closes it, and so does removing the isolated texture from its material.

Two rows of one material that use the same texture with a different UV set or `KHR_texture_transform` are separate views, each shown the way that row maps it. Alpha does not cut holes in the isolated surface, except where a baked [opacity micromap](#opacity-micromap-ext_mesh_opacity_micromap) already does in hardware.

---

## Material Feature Showcase

The ray tracing path tracer implements all glTF PBR material extensions with physically accurate results. Here is a selection of material features in action:

| | |
|--|--|
| Anisotropy | ![](images/AnisotropyBarnLamp.jpg) ![](images/AnisotropyDiscTest.jpg) ![](images/AnisotropyRotationTest.jpg) ![](images/AnisotropyStrengthTest.jpg) <br> ![](images/CompareAnisotropy.jpg)|
| Attenuation | ![](images/DragonAttenuation.jpg) ![](images/AttenuationTest.jpg)|
| Alpha Blend | ![](images/AlphaBlendModeTest.jpg) ![](images/CompareAlphaCoverage.jpg) |
| Clear Coat | ![](images/ClearCoatCarPaint.jpg) ![](images/ClearCoatTest.jpg) ![](images/ClearcoatWicker.jpg) ![](images/CompareClearcoat.jpg)|
| Dispersion | ![](images/DispersionTest.jpg) ![](images/DragonDispersion.jpg) ![](images/CompareDispersion.jpg) |
| IOR | ![](images/IORTestGrid.jpg) ![](images/CompareIor.jpg) |
| Emissive | ![](images/EmissiveStrengthTest.jpg) ![](images/CompareEmissiveStrength.jpg) |
| Iridescence | ![](images/IridescenceAbalone.jpg) ![](images/IridescenceDielectricSpheres.jpg) ![](images/IridescenceLamp.jpg) ![](images/IridescenceSuzanne.jpg) |
| Punctual Lights | ![](images/LightsPunctualLamp.jpg) ![](images/light.jpg) |
| Sheen | ![](images/SheenChair.jpg) ![](images/SheenCloth.jpg) ![](images/SheenTestGrid.jpg) ![](images/CompareSheen.jpg) |
| Transmission | ![](images/TransmissionRoughnessTest.jpg) ![](images/TransmissionTest.jpg) ![](images/TransmissionThinwallTestGrid.jpg) ![](images/CompareTransmission.jpg) <br> ![](images/CompareVolume.jpg) ![](images/GlassBrokenWindow.jpg) ![](images/MosquitoInAmber.jpg) |
| Volume | ![](images/volume.png) ![](images/volume_scatter.png) |
| Variant | ![](images/MaterialsVariantsShoe_1.jpg) ![](images/MaterialsVariantsShoe_2.jpg) ![](images/MaterialsVariantsShoe_3.jpg) |
| Others | ![](images/BoxVertexColors.jpg) ![](images/Duck.jpg) ![](images/MandarinOrange.jpg) ![](images/SpecularTest.jpg) ![](images/NormalTangentTest.jpg) ![](images/NormalTangentMirrorTest.jpg) <br> ![](images/BarramundiFish.jpg) ![](images/CarbonFibre.jpg) ![](images/cornellBox.jpg) ![](images/GlamVelvetSofa_1.jpg) ![](images/SimpleInstancing.jpg) ![](images/CompareSpecular.jpg) |

---

## Tools

### GPU Profiler

Measure time spent on each rendering stage (path tracing, rasterization, tone mapping, UI) with per-frame GPU timestamps.

![](images/profiler.png)

### Logger

A dockable log window showing all application messages. Filter by level (Info, Warning, Error) to focus on what matters.

![](images/logger.png)

### NVML GPU Monitor

Real-time GPU monitoring via NVML: temperature, power draw, memory usage, and clock speeds. Useful for identifying thermal throttling during long renders.

![](images/nvml.png)

### Tangent Space Repair

Repair or regenerate the model's tangent space when normal maps look incorrect or tangent-related validation errors appear.

| Method | Description |
|---|---|
| **Simple** | UV gradient method — fast, good for most cases. Based on [Foundations of Game Engine Development](https://foundationsofgameenginedev.com/FGED2-sample.pdf). |
| **MikkTSpace** | Industry-standard algorithm from [mikktspace.com](http://www.mikktspace.com/). Handles UV seams correctly with vertex splitting. |

### Shader Hot-Reload

Press **Ctrl+Shift+R** or use `Tools > Reload Shaders` to hot-reload all Slang shaders without restarting the application. Shader source files in the `shaders/` directory are recompiled on-the-fly, making it ideal for rapid shader development and debugging.

> **Note:** Hot-reload requires the Slang compiler and shader source files to be accessible at runtime (handled automatically by the build system's `copy_to_runtime_and_install`).

### Exporting Images

| Action | Shortcut | Description |
|---|---|---|
| **Save Image** | `Ctrl+Alt+I` | Save the current tonemapped render to a PNG file (alpha channel preserved for compositing), without the light and camera glyphs. |
| **Save Screen Image** | `Ctrl+Alt+Shift+I` | Save a screenshot of the full application window including UI. |

Both are also available from **File > Save Image** and **File > Save Screen Image**.

### Rendering an Image

**File > Render Image...** (`Ctrl+Alt+R`) renders the scene with all the current settings at a resolution
and sample count of your choice, whatever the size of the viewport. It runs in the application: the
render targets take the image's size, the viewport shows the image accumulating (fitted, not stretched),
and the editor is locked until the image is saved or you **Cancel**, so nothing restarts the
accumulation. The viewport's size and sample cap then come back. Only the path tracer renders images.
A final denoise, if one is on, is part of the saved image. The result window offers **Open Image** and
**Open Folder**. The resolution can keep its aspect ratio (**Lock aspect ratio**).

The popup can also **Save Recipe Only** and **Copy Render Command**. A *recipe* is a plain command-line
config file holding the scene, the environment (an HDR file, or a sky written next to the recipe as
`.sky.json`), the camera, every setting that differs from its default, and `--headless`. Render it
later, with this build or any other, by passing it as the argument:

```bash
vk_gltf_renderer my_render.recipe.txt
vk_gltf_renderer my_render.recipe.txt --ptMaxSamples 4096 --size 3840 2160 --output big.png
```

Later options win over the recipe. Settings are written by name and only when changed, so a build that
lacks one of them is the only thing that can object: the parser stops at an option it does not know.
The scene is read from its file on disk, so save edits first; the animation time is not recorded.
The code is
in `src/ui_render_image.*` (popup, progress strip, result window, the render's state) and
`src/renderer_recipe.cpp` (what the recipe contains, and the render
itself: `startStillRender`, `updateStillRender`, `finishStillRender`).

### Statistics

Open via **Windows > Statistics**. Shows scene counts (nodes, primitives, materials, triangles, lights,
textures, images). For a scene that references other glTF files, a **Referenced Files** row gives the
number of distinct files (a file placed many times counts once). **Copy to Clipboard** includes the same
counts.

### Memory Statistics

Open via **Windows > Memory Usage**. Displays GPU memory allocation broken down by category (textures, buffers, acceleration structures, etc.). Useful for tracking memory consumption on large scenes.

### Presentation Mode

Press **F11** (or **View > Presentation Mode**) to show the viewport alone: every panel, the menu bar
and the toolbar are hidden, and the window becomes borderless and covers the whole monitor it is on.
It is a borderless window rather than exclusive full screen, so **Alt-Tab** to another application
(e.g. slides on a second screen) and back is instant. Camera navigation works as usual, and
**Home** flies back to the home camera (this works in the viewport outside presentation mode too).

Press **F11** or **Esc** to leave: the panels, the menu bar, and the window's position, size and
maximized state come back exactly as they were. The hidden layout is never written to the `.ini`,
and closing the application while presenting restores the layout first, so the next launch is
unaffected. It can also be turned on from the command line (`--presentationMode 1`), a benchmark
script, or MCP (`presentationMode`); it is ignored in headless runs.

### Resetting the UI and Settings

Two entries at the bottom of the **Windows** menu put the application back to a known state without
having to quit and delete the `.ini`:

- **Reset UI Layout** — re-docks every panel where a fresh run puts it, leaving all settings alone.
  Use it after a panel has been dragged somewhere unhelpful or ended up floating off-screen.
- **Reset All to Default** — asks for confirmation, then returns every setting to its built-in
  default *and* restores the default layout: the state of a first launch with no `.ini`. The loaded
  scene, its edits, and the loaded environment image stay as they are -- but every *setting* resets,
  including the ones that drive the environment (sky vs. HDR, lighting, background), so the image
  can visibly change. This is not undoable with `Ctrl+Z`.

Both are also reachable from a script, a benchmark sequence, or MCP as `--resetUiLayout` and
`--resetAllToDefault`, which is how the behavior is exercised in a scripted UI run.

---

## Help

The **Help** menu holds:

- **Keyboard & Mouse** (**?**): the **Camera** tab is the mouse table described under
  [Camera](#controls) plus the clicks and the camera keys; the **Shortcuts** tab lists every keyboard
  shortcut by menu, including the modifiers for dropping a file under File and Esc for leaving
  presentation mode under View, searchable by action or by key (for example `save` or `ctrl+shift`).
  Keys light up while held.
- **User Guide**, **Release Notes**, **Report an Issue**: open the project's GitHub pages.
- **About**: version, GPU, driver and Vulkan version, with a **Copy** button for issue reports.

---

## Configuration

### Settings File

The application creates a `vk_gltf_renderer.ini` file next to the executable, which persists:

- UI layout and window positions (via ImGui)
- User preferences (axis visibility, grid display, gizmo state)
- Selected renderer type (path tracer or rasterizer)
- Path tracer settings (technique, adaptive sampling, performance target)
- DLSS settings (enable, size mode)
- Last used environment and rendering options

If you encounter UI issues or want to reset all settings to defaults, use **Windows > Reset All to
Default** (see above), or quit and delete this file — it is recreated with default values on the
next launch.

### Command-Line Reference

Every setting can be set from the command line as `--name value`. For the full list, with types and
ranges, run:

```bash
vk_gltf_renderer --help
```

The list is generated from the settings themselves, so it is always current. The same names work in
`--configfile` files and benchmark scripts.

Headless render:

```bash
vk_gltf_renderer --headless --scenefile shader_ball.gltf --hdrfile daytime.hdr --envSystem 1 --frames 1000 --output render.jpg
```

Scripted benchmark:

```bash
vk_gltf_renderer --benchmark 1 --size 1920 1080 --sequencefile utils/benchmark/quick.cfg \
  --scenefile shader_ball.gltf --hdrfile std_env.hdr
```

See [Benchmarking](benchmarking.md) for headless A/B timing, the script format, and `--outputSamples`
(save a convergence series, e.g. `1,2,4,8,...` samples per pixel, from a single run). The optional
image-generation bridge (`--agenticBridgeRoot`, `--agenticBridgeInit`, and the **Agentic** window
on F7) is covered in [ComfyUI Agentic Setup](comfyui-agentic-setup.md).

---

## Utilities

### USD conversion

The renderer loads no USD itself. USD stages (`.usd`, `.usda`, `.usdc`, `.usdz`) are converted to glTF
offline by the separate `usd_to_gltf` repository: one stage to one file, or per asset and assembled
with glTF 2.1 external assets for very large stages, plus name-based material recipes. Its
"Open in renderer" starts this repository's Release build when `usd_to_gltf` is checked out next to it.
<!-- TODO: link usd_to_gltf once it has a public URL -->

### gltf-material-modifier.py

Located in `utils/gltf-material-modifier.py`. A Python 3 script to batch-modify materials in a glTF file and optionally reorient the scene from Z-up to Y-up.

```
usage: gltf-material-modifier.py [-h] [--metallic METALLIC] [--roughness ROUGHNESS] [--override] [--reorient]
                                 input_file output_file
```

| Argument | Description |
|---|---|
| `input_file` | Path to the input glTF file |
| `output_file` | Path to save the modified glTF file |
| `--metallic` | Set metallic factor (default: 0.1) |
| `--roughness` | Set roughness factor (default: 0.1) |
| `--override` | Override existing material values |
| `--reorient` | Reorient the scene from Z-up to Y-up |

---

## Troubleshooting

**Application won't start / black screen**
- Ensure you have an NVIDIA RTX GPU with up-to-date drivers (535+).
- Verify the Vulkan SDK is installed: run `vulkaninfo` from a terminal.
- Try with validation layers: `--vvl` to get detailed Vulkan error messages.

**Running on a non-NVIDIA GPU (AMD)**
- The renderer targets NVIDIA RTX; other ray-tracing GPUs run with reduced features. On AMD, DLSS, OptiX, SER and opacity micromaps are unavailable, and the path tracer always uses the Ray Tracing Pipeline (Ray Query is greyed out).
- Use the release binaries, or build with `-DSHADER_DEBUG_LEVEL=0` (or `1`): AMD's driver crashes compiling shaders that carry full debug info, which a default local build embeds.
- A GPU without hardware ray tracing (for example, many integrated GPUs) cannot run the renderer: it logs the missing Vulkan extensions and exits, with a message box on Windows.
- `--device <index>` selects a GPU on a multi-GPU system.

**DLSS not available**
- DLSS requires an RTX 20-series or newer GPU and the `USE_DLSS=ON` CMake option.
- Check that the NGX runtime is present; it is downloaded automatically during the build.
- The application will still run with DLSS disabled if hardware support is missing.

**OptiX AI Denoiser not working**
- Ensure the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) is installed and found by CMake.
- On Windows, `cudart64_*.dll` is delay-loaded — the application starts without it, but the denoiser tab will show as unavailable.
- OptiX headers are auto-downloaded; no separate OptiX SDK install is needed.

**OIDN AI Denoiser unavailable**
- vk_oidn needs 16-bit float shader support, `VK_KHR_push_descriptor` and a few core Vulkan 1.3 features; a line in the log says when its context could not be created, and why.
- The prebuilt vk_oidn package exists for Windows x64 and Linux x64 only; on other platforms CMake disables `USE_OIDN_DENOISER` with a warning.

**Shader hot-reload fails (Ctrl+Shift+R)**
- Hot-reload requires the Slang compiler and shader source files to be accessible at runtime.
- Verify the `shaders/` directory is present next to the executable (handled by `copy_to_runtime_and_install`).

**Resetting UI layout**
- Delete the `vk_gltf_renderer.ini` file next to the executable. It will be recreated with defaults on the next launch.

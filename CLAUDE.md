# CLAUDE.md — Agent guide for vk_gltf_renderer

Read this first. It is a **router**, not a manual: it points you at the right
doc and states the rules to follow. Keep it thin — deep knowledge lives in
`docs/`. If you change an architectural invariant, update the relevant `docs/`
file **and** this file in the same commit.

## What this is

A Vulkan **ray tracing** renderer for glTF 2.0 scenes, built on
[nvpro_core2](https://github.com/nvpro-samples/nvpro_core2) with
[Slang](https://github.com/shader-slang/slang) shaders. Two render paths share
the same Vulkan resources and scene data:

- **RTX path tracer** (`renderer_pathtracer`) — the authoritative, high-quality
  reference for glTF PBR material evaluation and new extensions.
- **Rasterizer** (`renderer_rasterizer`) — a fast preview path for interaction
  and editing. Not the material reference.

C++20. Host and device share structs via `shaders/shaderio.h`.

## Where to read before you code (do this instead of grepping the whole tree)

| Your task | Read |
|---|---|
| Understand overall architecture, app lifecycle, source map | [docs/developer.md](docs/developer.md) |
| Scene data flow: Model → RenderNodes → GPU SSBO / BLAS / TLAS | [docs/RENDERING_ARCHITECTURE.md](docs/RENDERING_ARCHITECTURE.md) |
| glTF 2.1 multi-file scenes, read-only flagging, re-externalize on save | [docs/external_assets.md](docs/external_assets.md) |
| Any other glTF 2.1 work: status, `PROVISIONAL` markers for draft-spec choices, the tinygltf fork, test fixtures | [docs/gltf_2_1.md](docs/gltf_2_1.md) |
| KHR_interactivity behavior graphs: node execution, event wiring, coverage status | [docs/interactivity.md](docs/interactivity.md) |
| Beta caustics, a guide for newcomers: why, how it works step by step (photons, splats, the photon map, the partition, the aim, the grid, the gather), settings, what was measured, ideas to improve it | [docs/caustics.md](docs/caustics.md) |
| Sky models: physical atmosphere, gradient, units and calibration, the sun, glTF mapping | [docs/sky.md](docs/sky.md) |
| The shadow catcher: the ratio estimator, what cancels, the alpha matte, what it does not reproduce yet | [docs/shadow_catcher.md](docs/shadow_catcher.md) |
| The path tracer shader for newcomers, function by function (`processPixel` → `pathTrace` → `pathTraceOneBounce`): payload, hit state, environment MIS, light choice, lobes, evaluation vs sampling, the shadow ray, volumes | [docs/pathtracer_walkthrough.md](docs/pathtracer_walkthrough.md) |
| The math of `bsdf::evaluateMis` and `bsdf::sample` (value, pdf, weight, L, event), field by field, with the core (Lambert + GGX + Fresnel), each `KHR_materials_*` extension as a change to a lobe, and what we add beyond the specification; math, source link and function for every formula | [docs/khronos_pbr_implementation.md](docs/khronos_pbr_implementation.md) |
| Details behind that guide: mirror-only materials, index-matched boundaries, volume transport and the path estimator, the thin-film model, the rasterizer, tests and known gaps, the reference algorithm | [docs/khronos_pbr_appendices.md](docs/khronos_pbr_appendices.md) |
| Environment *pipeline*: the analytic bake, lighting vs background fields, preview/commit | [docs/developer.md](docs/developer.md) (§ Environment Lighting) |
| MCP shader timing, comparing ray query with RTX and SER, and profiling with Nsight Graphics | [docs/mcp.md](docs/mcp.md) |
| Runtime behavior, editor workflows, features | [docs/user-guide.md](docs/user-guide.md) |
| DLSS / OptiX / OIDN denoising, motion vectors, jitter/reset (incl. why animated meshes ghost) | [docs/denoising.md](docs/denoising.md) |
| Windows clean / incremental build performance, CMake-GUI, PCH and unity tradeoffs | [docs/developer.md](docs/developer.md) (§ Windows build performance) |
| Headless timing / scripted GPU benchmarks / convergence against each build's own reference | [docs/benchmarking.md](docs/benchmarking.md), [utils/benchmark/README.md](utils/benchmark/README.md) |
| File > Render Image, render recipes (`vk_gltf_renderer <recipe>`) | [docs/user-guide.md](docs/user-guide.md) (§ Rendering an Image); code in `src/ui_render_image.*`, `src/renderer_recipe.cpp` |
| Capture the UI (panels + viewport) or script-drive selection to review UI/UX | [docs/benchmarking.md](docs/benchmarking.md) (§ UI inspection) |
| Test suite: running (CTest vs. direct), adding tests, benchmarks | [tests/README.md](tests/README.md) |
| Where scene/model assets come from | [docs/external_assets.md](docs/external_assets.md), [docs/resources.md](docs/resources.md) |

`docs/developer.md` contains the full annotated `src/` and `shaders/` file map —
use it to locate a subsystem instead of fanning out readers across the tree.

## Source of truth — read the code, not the doc

For anything the compiler or loader **enumerates or enforces**, the code is authoritative and
docs drift. Grep the symbol below instead of trusting a prose list, and when a doc disagrees
with the code, the code wins (fix the doc — see "Keep the docs true").

| You need… | Grep / read this (authoritative) |
|---|---|
| Supported glTF extensions | `m_supportedExtensions` in `src/gltf_scene.cpp` |
| glTF versions that load, the version a save writes, what counts as a 2.1 feature | `src/gltf_version.cpp` |
| Image formats a glTF texture can be (DDS, KTX, WebP, OpenEXR, stb formats) and the Vulkan format each decodes to | `loadFromMemory` in `src/gltf_image_loader.cpp`; the OpenEXR rules are in [docs/developer.md](docs/developer.md) § OpenEXR material textures |
| Visualization / debug modes | `enum Visualization` in `shaders/shaderio.h` |
| Environment types | `enum EnvSystem` in `shaders/shaderio.h`, and the picker in `src/ui_renderer.cpp` |
| Command-line / MCP / persisted settings (names, defaults, whether they persist) | `m_settings.add(...)` in `src/renderer*.cpp`, plus `parameterRegistry.add(...)` in `src/main.cpp` and `src/benchmarking.cpp` |
| Menu commands, their labels and keyboard shortcuts (including Esc in presentation mode and the file-drop modifiers) | `GltfRenderer::registerCommands()` in `src/ui_renderer.cpp` (the `ui::CommandRegistry`, `src/ui_commands.hpp`) — menus, toolbar, key handling and Help > Keyboard & Mouse all read it |
| Viewport mouse bindings (camera drags, wheel, click to select, double-click to set the point of interest) and camera movement keys | `kBindings` in `src/camera_controls.cpp` — the manipulator, the viewport input handling, `mouseClickedInViewport()` and Help's Camera tab all read it |
| Menu layout, UI panels | menu/UI builders in `src/ui_renderer.cpp` (and other `src/ui_*`) |
| Elements-list categories, columns, CRUD | `ensureElementRegistry()` (the `ElementTypeDesc` array) in `src/ui_scene_browser_elements.cpp` |
| Material extension gates | `MAT_EXT_*` in `shaders/gltf_material_config.h`, `GLTF_USE_*` in `shaders/gltf_eval_config.h` |
| Host/device structs & layout | `shaders/shaderio.h` + the `*_io.h.slang` / `*_shaderio.h.slang` headers |
| Which files are tests/benchmarks | `tests/CMakeLists.txt` |
| MCP tool names, schemas, and annotations | `registerTool(...)` in `src/mcp_timing.cpp` |
| CMake options & defaults | root `CMakeLists.txt` |

## Source layout (one line each; full map in developer.md)

- `src/renderer*.{cpp,hpp}` — render backends (`BaseRenderer` → `PathTracer` /
  `Rasterizer`), plus a separate `Silhouette` compute pass, all orchestrated by
  `renderer.cpp` (`GltfRenderer`).
- `src/gltf_scene*.{cpp,hpp}` — scene loading, GPU upload (`SceneVk`),
  acceleration structures (`SceneRtx`), editing, animation, merge, compaction. glTF 2.1 external
  assets are placed by `gltf_scene_external_assets.cpp`, each referenced file loaded once per scene
  and static content drawn as instance sets.
  Image lookup probes use the silent helper in `gltf_scene_loading.hpp`; external assets register
  each search folder once (see `docs/developer.md`, Image path resolution).
- `src/env_baker.*`, `src/gltf_environment_sky.*` — the analytic sky bake (an authored or
  physical sky becomes the same lat-long image + alias table an HDR file would) and
  `OMI_environment_sky` load/save.
- `src/sky_bruneton.*` — the Bruneton precomputed-atmospheric-scattering LUTs and the six compute
  passes that build them. The only physical sky; the older MDL one was deleted from this repo (it
  stays in `nvpro_core2` for other samples).
- `src/sun_position.*` — NOAA solar position, behind the Environment panel's Time of Day widget.
  A pure function with no dependency on the rest of the renderer; nothing else links against it.
- `src/sky_preset.*` — `.sky.json`: one sky as a file of its own. The text layer only; the
  serializer is `gltf_environment_sky`'s, so a preset and a glTF cannot drift.
- `src/ui_*` — ImGui panels (inspector, scene browser, animation, environment);
  viewport and menus live in `ui_renderer.cpp`. One panel per file. The Scene Browser's **Elements** tab is
  data-driven: one `ElementTypeDesc` per glTF collection
  (`ui_scene_browser_elements.cpp`) feeds a single generic list renderer. Menu items, toolbar
  toggles and keyboard shortcuts are commands in one registry (`ui_commands.hpp`, filled by
  `registerCommands()`); keys are routed with `ImGui::Shortcut()`.
- `src/mcp_timing.{cpp,hpp}` — the optional MCP endpoint (`--mcp`): recompile
  shaders and time a GPU pass, so an agent can measure a shader change. Loading
  and every other setting go through the parameter registry instead. Built only
  when `NVPRO2_ENABLE_nvmcp` is on. The benchmark clients in `utils/benchmark/` use
  `techniques.py` for uninstrumented timings and `nsight_trace.py` for native Nsight
  Graphics MCP captures and clock-verified timings. See [docs/mcp.md](docs/mcp.md).
- `src/dlss*`, `src/optix_denoiser*`, `src/oidn_denoiser*`, `src/vk_cuda*` — AI denoisers + CUDA interop
  (OIDN runs on Vulkan compute through the prebuilt [vk_oidn](https://github.com/nvpro-samples/vk_oidn) package).
  `src/denoiser_handoff*` blends from DLSS-RR's image to OptiX / OIDN's when both are on
  ([docs/denoising.md](docs/denoising.md#dlss-hand-off)).
- `src/gizmo_*` — transform gizmo, grid, and the overlay (`gizmo_overlay_vk` draws layers of `OverlayList`s,
  segments and shapes placed, projected and widened on the GPU, in the world or anchored at a size in pixels; the
  bounding volumes are its first layer, built by `gltf_bounding_volume_lines` (each shape stored once, drawn per volume
  as an instance), and the light and camera glyphs its second, built and picked by `gizmo_node_icons`).
- `shaders/*.slang` + `shaders/shaderio.h` — GPU code and host/device structs.

## Invariants — do not break these

- **The two render paths share resources.** Scene buffers, textures, and
  descriptors are built once and consumed by both. A change for one path must
  not fork or duplicate that shared state — if you touch shared resources,
  verify both paths still work.
- **RenderNode / RenderPrimitive arrays are derived and regenerated** from the
  glTF model (see RENDERING_ARCHITECTURE.md). Don't hand-mutate them as if they
  were source of truth; drive changes from the model / editor path so GPU SSBO
  and TLAS stay in sync.
- **The path tracer is the material reference.** New glTF material extensions
  land in the path tracer's Slang material eval first
  (`shaders/gltf_material_eval.h.slang`, gated by `MAT_EXT_*` flags in
  `shaders/gltf_material_config.h`). The rasterizer follows, it does not lead.
- **Host/device structs live in `shaders/shaderio.h`** (and the `*_io.h.slang` /
  `*_shaderio.h.slang` headers). Change both sides together; never let CPU and
  GPU layouts drift.
- **Every user-settable value is declared once**, through `SettingsRegistry`
  (`src/settings_registry.hpp`). One call feeds the command line, benchmark
  sequences, MCP, and the persisted `.ini`; `Persist` says whether it survives a
  restart. Never register a setting in two places again — that is what let the
  two old lists drift.
- **Scene editing is non-destructive** and fully undoable — route mutations
  through the editor + `undo_redo` system, not ad-hoc.
- **Scene, model, and Vulkan state is application-thread-owned.** An MCP tool
  that touches them sets `runOnApplicationThread` and stays short. A tool that
  waits on rendered frames must not, since the application thread is the one
  producing them — `GltfRenderer::measureTimer` is the deliberate exception and
  reads only the profiler's mutex-guarded snapshots, never the scene.

## Fix what you find — auto-fix on discovery

When you find a bug, drift, gap, or clear defect while working — **even if it's outside the scope
of the current task** — fix it in the same change instead of only reporting it. Don't leave
known-bad code or docs behind. ("Keep the docs true" below is the docs-specific instance of this.)

- **Fix it now:** typos, stale/incorrect docs, dead code, obvious bugs, missing null checks, wrong
  comments. Root-cause it (no symptom patches), prefer the elegant fix, and verify (build / test /
  inspect) before claiming done.
- **Ask first:** scope-expanding or architectural changes, public API / on-disk-format / behavior
  changes, anything destructive (deleting files, migrations, history rewrites), or anything that
  would break an **Invariant** above.
- **Can't fix it now?** Leave a visible marker and call it out in your summary so the next reader
  (or a grep) finds it — e.g. `// TODO:` or `<!-- DRIFT? doc says X; code does Y -->`. Never
  silently leave known-bad text, and never guess a fix you can't verify.

## Keep the docs true — every agent maintains this

The **code is the source of truth.** The docs (`docs/`, this file, `README.md`)
exist to explain *how things work at a high level* and to point at *where* they
live. They must never restate what the code already says — no copied signatures,
no exhaustive enumerations the code defines, no line-by-line narration that
drifts the moment someone edits.

This is a public, NVIDIA-facing repository read by many developers. Hold the
docs to the same bar as the code: accurate, concise, professional. As you work,
you are expected to keep them that way:

- **Fix drift when you see it.** If a doc is wrong, stale, or contradicts the
  code — even if it's outside your task — correct it or, if you can't verify the
  intended behavior, flag it clearly rather than leaving known-bad text.
- **Update docs in the same change as the code.** When you alter behavior that a
  doc describes (an invariant, a data-flow step, a workflow, a build option),
  update that doc and this file together. A code change that invalidates a doc
  is not complete until the doc is fixed.
- **Complete what's missing.** When you add a feature or glTF extension, add its
  high-level explanation and a pointer to the right file — enough for the next
  reader to find and understand it, not a re-implementation in prose.
- **Verify before you trust.** A doc may lag the code. Before relying on a doc claim that
  names a symbol, flag, value, or path, grep it (see "Source of truth"). If it no longer
  exists or disagrees with the code, treat the code as correct and repair the doc.
- **Flag what you can't verify.** If you spot likely drift but can't confirm the intended
  behavior, leave a visible marker instead of silent bad text — e.g.
  `<!-- DRIFT? doc says X; src/foo.cpp seems to do Y -->` — so the next reader (or a grep)
  finds it.

**Never hard-code in docs** (these are exactly what drifts — link to the symbol instead):

- Enumerations the code defines (extensions, visualization modes, CLI flags, enum values).
- Exact numeric values the code owns (thresholds, sizes, offsets, frame counts).
- Verbatim struct layouts or function signatures — describe the role, point to the header.
- Source line numbers — reference a symbol or section anchor, never `around line N`.

**When you change code, update its doc (reverse of the routing table):**

| You changed… | Update |
|---|---|
| Scene sync / dirty-flag / BLAS-TLAS data flow | [docs/RENDERING_ARCHITECTURE.md](docs/RENDERING_ARCHITECTURE.md) |
| App lifecycle, source layout, material fork, build/test | [docs/developer.md](docs/developer.md) + this file |
| A user-facing feature, menu, or shortcut | [docs/user-guide.md](docs/user-guide.md); a command or shortcut goes in `registerCommands()` (Help lists it from there) — see developer.md § Add a command |
| DLSS/OptiX/OIDN, motion-vector / jitter / reset behavior | [docs/denoising.md](docs/denoising.md) |
| A sky model, its units, the sun, or the `OMI_environment_sky` mapping | [docs/sky.md](docs/sky.md) |
| The flow of `shaders/gltf_pathtrace.slang` (a step of the bounce, the loop, `PathStepResult`, `BounceScratch`, the payload) | [docs/pathtracer_walkthrough.md](docs/pathtracer_walkthrough.md); its figures are `docs/images/pathtracer/generate_figures.mjs` |
| The shadow catcher (the infinite plane's catching mode, its estimator or its alpha) | [docs/shadow_catcher.md](docs/shadow_catcher.md) |
| The BSDF (lobes, weights, sampling, MIS) or a material extension's evaluation | [docs/khronos_pbr_implementation.md](docs/khronos_pbr_implementation.md) (section 3 is the two calls; [the appendices](docs/khronos_pbr_appendices.md) hold the tests and the rest) |
| Environment sources, the sky bake, or the lighting/background split | [docs/developer.md](docs/developer.md) + [docs/user-guide.md](docs/user-guide.md) |
| glTF 2.1 external-asset load/save/edit behavior | [docs/external_assets.md](docs/external_assets.md) |
| Other glTF 2.1 support, a draft-spec assumption, or the tinygltf fork | [docs/gltf_2_1.md](docs/gltf_2_1.md) (status, patch log); mark draft-spec choices `PROVISIONAL(...)` and add a fixture to `tests/gltf_2_1/generate_fixtures.py` |
| KHR_interactivity node coverage, execution model, event wiring | [docs/interactivity.md](docs/interactivity.md) |
| MCP tools or the timing measurement | [docs/mcp.md](docs/mcp.md) |
| Headless/benchmark flags or output format | [docs/benchmarking.md](docs/benchmarking.md), `utils/benchmark/README.md` |
| Added a glTF material extension | path tracer eval first, then README extension list + developer.md checklist |

## Conventions

- **Reuse before you write.** Prefer existing nvpro_core2 helpers (`nvvk`,
  `nvapp`, `nvutils`, `nvgui`) and the project's own utilities over new code.
  Check `docs/developer.md` and the sibling `nvpro_core2/` repo first. Keep it
  DRY — this codebase is meant to grow cleanly, not accrete duplicates.
- Match the naming and file-pairing already in `src/` (`foo.cpp` / `foo.hpp`,
  `*_vk` for Vulkan-resource owners, `ui_*` for panels, `gltf_scene_*` for
  scene subsystems).
- Slang shaders, not GLSL. Shader hot-reload is **Ctrl+Shift+R** at runtime.
- **Text files are stored as LF**, enforced by `.gitattributes` (`* text=auto`).
  Your working tree follows your own `core.autocrlf` / `core.eol`, not your OS:
  `autocrlf=true` gives CRLF, `input` gives LF, and `false` defers to `core.eol`
  (default `native` — CRLF on Windows). All of them round-trip cleanly, so keep
  whichever you use; set `core.eol=lf` if you want LF locally. Never commit
  a file with CRLF and never use `* -text`; both reintroduce the whole-file diffs
  that renormalization removed.

## Build / run / test

```bash
# Sibling clone recommended: nvpro_core2 next to vk_gltf_renderer
# (CMake auto-downloads nvpro_core2 into build/_deps if not found locally)
# Windows: fast build options default ON with MSVC (also in CMake-GUI).
# See docs/developer.md § Windows build performance for CMake-GUI and build-mode tradeoffs.
cmake -B build -S . -A x64
cmake --build build --config Release
./_bin/Release/vk_gltf_renderer.exe

# Linux
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./_bin/Release/vk_gltf_renderer
```

Key CMake options: `USE_DLSS`, `USE_OPTIX_DENOISER`, `USE_OIDN_DENOISER`, `USE_DRACO`,
`NVPRO2_ENABLE_nvmcp` (all `ON`; the last one adds the `--mcp` endpoint and fetches
cpp-mcp at configure time — see [docs/mcp.md](docs/mcp.md)),
`BUILD_TESTING` (`OFF` — turn on to build unit tests + benchmarks; `ctest` runs the
unit tests, run the benchmark executable directly). See `tests/README.md` and
`docs/benchmarking.md`.

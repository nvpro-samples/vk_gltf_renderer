# MCP shader timing

An optional [Model Context Protocol](https://modelcontextprotocol.io) endpoint that lets an AI
agent measure the cost of a shader or render-configuration change against the running renderer.

It is scoped to that one job: load what you want to measure, change the configuration, measure.
There is no scene editing and no asset authoring — the whole feature is
`src/mcp_timing.{cpp,hpp}` plus a handful of lines in `main.cpp`.

## Enable it

Built by default (`NVPRO2_ENABLE_nvmcp`, see the root `CMakeLists.txt`). Enabling it makes
nvpro_core2 fetch its pinned cpp-mcp dependency at configure time; turn the option off to avoid
that download and drop the feature entirely.

```bash
./_bin/Release/vk_gltf_renderer.exe --mcp --scenefile <scene.gltf>
```

The server listens on `http://127.0.0.1:7671/mcp` (Streamable HTTP). Use `--mcpPort` for a
different port. Point your agent's MCP client at that URL — for Claude Code, `claude mcp add
--scope local --transport http vk_gltf_renderer http://127.0.0.1:7671/mcp`, which keeps the
registration on your machine rather than in the repository.

**For a repeatable comparison**, run [techniques.py](../utils/benchmark/techniques.py) from the
repository root. It starts its own headless renderer on a temporary loopback port. For interactive
measurements, leave the window visible and untouched throughout each window.

```bash
python utils/benchmark/techniques.py resources/shader_ball.gltf --json build/techniques.json
```

The script rotates ray query, RTX and RTX with SER through the same positions, warms up after
each switch and reports the median of the GPU timer medians. It reads back the active settings
to catch unsupported SER. Both RTX variants use the same timer name. Check the spread in the JSON
before interpreting a small difference. Run a surface scene and a scattering scene separately.

### Using Nsight Graphics MCP

[Nsight Graphics MCP](https://docs.nvidia.com/nsight-graphics/UserGuide/automation.html) controls GPU Trace.
The renderer has its own MCP endpoint. [nsight_trace.py](../utils/benchmark/nsight_trace.py)
uses both. It launches the renderer through Nsight, waits for real GPU samples via the renderer,
checks the active backend and triggers one capture. It closes the target before reopening the trace.

Tested on Windows with Nsight Graphics 2026.4 and 2027.1 on an Ada GPU. Point `--ngfx` at the package's
`host/windows-desktop-nomad-x64/ngfx-mcp.exe`. Keep the matching target libraries in place.
The client starts the **native** stdio profile with flat tool discovery and `server/discover`.
The native protocol and schemas are version specific. See the package's
`docs/ngfx-mcp/McpAgentReference.md`. On 2026.4 the workflow profile's
`ngfx_take_gpu_trace` returned a null response even when the target was rendering.

```powershell
$ngfx = (Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.0' -Recurse -Filter ngfx-mcp.exe | Select-Object -First 1).FullName
python utils/benchmark/nsight_trace.py resources/shader_ball.gltf --ngfx $ngfx --mode RQ --out build/profile-rq
python utils/benchmark/nsight_trace.py resources/shader_ball.gltf --ngfx $ngfx --mode RTX+SER --out build/profile-ser
```

In `profile.json`, each hotspot's `percent` is its share of total samples. The values in
`stall_percent_of_scope` are percentages within that hotspot. The reader resolves names from
each capture because the numerical stall IDs can change between Nsight versions.

Use a new directory per run. Pass `--architecture` for another GPU family. The capture uses
a manual trigger and limits of 25 submits and 800 ms because headless runs have no presents.
For slow scenes try `--submits 5` to reduce the trace size and peak memory during analysis.
The script saves the trace and `profile.json`. It selects the middle `PathTracer::onRender`
marker by duration on the first queue, resolves counters by name and queries shader hotspots
for that same interval. The marker covers the path tracer, including active auxiliary work.
A hotspot percentage is a share of sampled PCs. It does not measure the wall time of a line.
Keep raw traces local because they can contain process names and source paths.

Use the same scene and options with `techniques.py` for timings without instrumentation.
Profiler sampling and clock changes can alter the ranking. Check multiple windows, GPU clocks
and fixed-seed linear HDR output. When a change advances the random stream differently, also
compare with independent seeds as described in [benchmarking.md](benchmarking.md).

### Timing at verified clocks

[GPU Trace](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-overview.html)
normally locks graphics to base frequency. On the tested Windows laptop the lock was
active during a manual session before triggering a trace. Use `--fixed-clocks`
to time all three backends in that session. Add `--mode RTX+SER` (or `RQ` or `RTX`)
to time three windows on one backend and avoid pipeline switches. The two integers are the
**expected** graphics and memory clocks in MHz. They are specific to the machine.

```powershell
nvidia-smi base-clocks
python utils/benchmark/nsight_trace.py resources/shader_ball.gltf --ngfx $ngfx --fixed-clocks 1110 8801 --out build/check-clocks
```

The client uses read-only NVML on a machine with one NVIDIA GPU. It checks both clocks
before and after each timer request and polls every 20 ms while the request runs, including
warmup. The session keeps shader profiling off and never triggers trace collection.
Each mismatch discards the window. After five attempts the run fails. Check `timing.json`
for poll counts and rejected frequencies. A clock sample can miss shorter excursions.
The session closes on completion or error. The script makes no system clock changes.

Monitor temperatures and power limits during repeated runs. Leave time to cool between
heavy scenes when needed. Keep both versions at the same resolution, sample count, depth,
camera, light settings and timing window lengths. A profiler attachment can affect the
driver, so compare timings within one method. Use separate traces to explain the results.

### Headless captures

Use `--headless --frames 0 --mcp` with a scene and a sample cap large enough to last until
`nvpro_shutdown`. An explicit sample cap ends the run when reached. Set `cameraString` (`"{eye}, {center}, {up}, {fov},
{near, far}"`, independent of the glTF cameras), wait for accumulation, then set `screenshot` to a
.png/.jpg path; `nvpro_save_screenshot` / `nvpro_capture_screenshot` need a swapchain.

## What it exposes

A handful of tools of its own — see the `registerTool(...)` calls in `src/mcp_timing.cpp` for the
authoritative names, schemas and descriptions:

| Tool | Purpose |
|---|---|
| `vk_gltf_reload_shaders` | Recompile Slang shaders from source and swap in the new pipelines |
| `vk_gltf_list_timers` | GPU profiler timer names available right now |
| `vk_gltf_measure` | Time one timer over a controlled window and return the distribution |

Loading is not a tool: set `scenefile` or `hdrfile` and it loads. Those parameters carry a
`callbackSuccess`, so the same write works from the command line, a benchmark sequence, and
`nvpro_set_parameters` alike. Both loads run synchronously on the application thread — the parse
and the Vulkan resource creation complete before the write returns. On failure the load leaves an
empty scene / no HDR (rather than silently continuing on the previous asset) and the callback in
`main.cpp` logs a warning naming the offending file, so a benchmark or agent cannot mistake stale
output for a successful swap. `nvpro_set_parameters` still reports the write itself as successful.

Everything else comes from nvmcp for free: reading and writing parameters, logs, application
state, screenshots, and shutdown.

**Every registered command-line parameter is settable at runtime**, except triggers (flags that
take no value, such as the benchmark script's reset and fit actions) and custom-parsed ones, which
nvmcp treats as actions rather than state and does not expose. That is
`NVPRO2_ENABLE_MCP_AUTO_PARAMETER_REGISTRY`, on by default here, so the parameter registry is the
single place to add a setting — register it for the command line and the agent can reach it. To
restart accumulation without a trigger, `vk_gltf_reload_shaders` resets it.

Names are grouped by prefix: `pt*` path tracer, `tm*` tonemapper, `hdr*`, `sky*`, `plain*`,
`gradient*` and `env*` environment (plus `sunAzimuth` / `sunElevation`, unprefixed because the sun
is shared by every sky type), `dlss*`/`optix*`/`oidn*` denoisers, `dbg*` debug views, `ui*` panels and
gizmo.

A parameter that names *state* the renderer reads each frame takes effect immediately. A parameter
that names an *action* needs a `callbackSuccess` to do anything — `scenefile` and `hdrfile` have
one, so they load on write. Anything consumed once at start-up and without a callback (`size`,
`device`, `frames`) still accepts a write and changes nothing.

## Measuring a change

```jsonc
// Pin a fixed-cost frame: no adaptive sampling, no denoiser, a fixed sample count.
nvpro_set_parameters {"values": {"ptAdaptiveSampling": false, "ptSamples": 10,
                                 "dlssEnable": false, "ptOptimalShader": true}}

vk_gltf_list_timers {}                                        // -> "Path Trace (RTX)", ...
vk_gltf_measure {"timer": "Path Trace (RTX)", "frames": 100, "warmup": 30}

// ... edit shaders/gltf_pathtrace.slang ...
vk_gltf_reload_shaders {}                                     // -> compile time
vk_gltf_measure {"timer": "Path Trace (RTX)", "frames": 100, "warmup": 30}
```

**Turn vsync off first** (View > V-Sync, or the `vsync` parameter registered in `src/main.cpp`). At a vsync-capped frame rate the GPU idles
between frames and its clocks drop, and the less busy the frame, the slower the same shader runs. A
frame that adds GPU work then makes its other passes faster: with vsync on, the path trace measured
about 5.4 ms with DLSS off and 4.9 ms with DLSS on at the same resolution; with vsync off, 4.2 ms and
5.3 ms. The same trap hides in any before/after comparison where the two sides differ in total GPU time.

**Compare the `median`.** It reproduces to roughly 1% here. The `mean` and `standardDeviation` are
inflated by occasional scheduling outliers and will hide a real change.

The window is sampled per frame after a reset, so it describes only what is running now — unlike
the profiler's own running average, which spans the whole session.

**Read the register count too.** When the device has `VK_KHR_pipeline_executable_properties`, every
path-tracer pipeline build logs what the driver compiled — `RQ pipeline executable 0 (CS): Register
Count=…, Local Memory Size=…, Shared Memory Size=…` (`PathTracer::logPipelineStatistics`; read it
with `nvpro_get_logs`). Registers decide how many warps an SM holds, and that decides most of this
kernel's speed; a spill shows as local or shared memory the shader never declared. NVIDIA's driver
reports the ray-query pipeline only, not the ray tracing one; use an Nsight Graphics GPU Trace for
that.

## Limitations and traps

- **A parameter can be set and have no effect.** Automatic exposure cannot tell which values are
  read only at start-up (`size`, `device`, `frames`, …). Those accept a write and change nothing.
  The server instructions list the settings that do take effect live.
- **An idle renderer records no timers.** The profiler rebuilds its snapshot each frame from the
  sections that actually ran, so once accumulation stops at `ptMaxSamples` the timer list goes empty
  and `vk_gltf_measure` times out. Raise `ptMaxSamples` to keep drawing.
- **The scene keeps warming up after the write returns.** `scenefile` completes CPU-side and
  installs the Vulkan resources before the write returns, but BLAS/TLAS builds and the initial
  data uploads are queued into a background pipeline that drains one submission per frame in
  interactive mode (headless/benchmark modes drain fully each frame). Frames drawn during that
  warm-up do record timers — for a partial scene — so sampling then gives a wrong number rather
  than an error (measured on Sponza: a 4x understatement). `vk_gltf_measure` sidesteps this by
  refusing to start until the requested timer produces a non-zero sample: the target section
  does not run until the pipeline it needs is live, so the first sample is also the first
  correct sample. Anything else reading timers straight after a load is on its own — insert a
  short delay or call `vk_gltf_list_timers` in a loop until it lists what you plan to measure.
- **`--headless --mcp` needs `--frames 0`.** With a frame budget the app renders it as fast as it
  can and exits, taking the endpoint with it.
- **One bad value rejects the whole write.** `nvpro_set_parameters` validates every entry first
  (unknown name, out-of-range value) and applies none if any fails, so check the response — a
  batch that mixes a rejected name with good ones silently changes nothing.
- **Interactive parameter writes can persist** in the `.ini` on shutdown. Headless and benchmark
  runs leave the interactive configuration alone.
- **The environment rebuild is not a profiler section.** `EnvBaker::commit()` records into its
  own single-time command buffers and submits them outside the frame, so no `vk_gltf_measure`
  timer covers it. It prints its own wall-clock breakdown to the log instead; wall-clock is
  faithful there because each stage submits and waits.
- **Timings are per view and per environment.** The cost depends on what the camera frames, at
  what resolution, and under which HDR, so a number is only comparable against another taken under
  the same conditions.
- **A playing animation never converges** — it resets accumulation every frame. Pause it before
  measuring.
- **Compiler diagnostics are not returned.** `vk_gltf_reload_shaders` reports wall-clock compile
  time and fails the call when the Slang compile fails, but not *why*. Read `nvpro_get_logs` for the
  errors. A failed compile does **not** leave the previous shader running: the renderer falls back
  to the build-time embedded SPIR-V, so measuring after a failed reload times that fallback.

## Adding a tool

One `registerTool(...)` call in `src/mcp_timing.cpp`. The important decisions:

- **`runOnApplicationThread`** — scene, model and Vulkan state are application-thread-owned, so a
  tool that touches them must set this true and stay short. A tool that *waits on rendered frames*
  must leave it false: the application thread is the one producing those frames, and blocking it
  would deadlock. `vk_gltf_reload_shaders` is the first kind, `vk_gltf_measure` the second.
- **Validate what you read.** nvmcp does not enforce `inputSchema`; the schema documents the tool
  for the agent, but the handler is what rejects bad input.

Renderer-side helpers live in the same file, defined as `GltfRenderer` members so the whole
optional feature stays in one translation unit.

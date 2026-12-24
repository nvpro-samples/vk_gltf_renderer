# Benchmark utilities

Scripts and configs for performance regression checks. Full documentation: [docs/benchmarking.md](../../docs/benchmarking.md).

## Layout

| File | Purpose |
|------|---------|
| `benchmark.py` | CLI entry point |
| `benchmark_paths.py` | Path, executable, and scene-list resolution |
| `benchmark_runner.py` | Subprocess orchestration for headless and sequencer runs |
| `benchmark_results.py` | JSON/log parsing, CSV output, and comparisons |
| `techniques.py` | Headless GPU pass comparison of ray query, RTX and RTX with SER via renderer MCP |
| `nsight_trace.py` | Capture one backend via Nsight Graphics MCP and report counters and shader hotspots for the same marker |
| `convergence.py` | Two builds, each against its own reference; convergence curves and OIDN error |
| `quick.cfg` / `matrix.cfg` | Sequencer scripts (optional, heavier) |
| `tests/` | Parser and comparison fixture tests |
| `output/` | Generated logs and CSV (gitignored) |

Run from the **repository root**:

```bash
# Recommended: headless wall time for 500 frames at 1 and 5 spp
python utils/benchmark/benchmark.py headless --scene resources/shader_ball.gltf --frames 500

# Optional: scripted GPU profiler matrix
python utils/benchmark/benchmark.py run quick.cfg --scene resources/shader_ball.gltf

# GPU pass times with repeated, order-balanced windows on a device with SER
python utils/benchmark/techniques.py resources/shader_ball.gltf --json build/techniques.json

# Use the native Nsight Graphics 2026.4 or 2027.1 server and an unused capture directory
python utils/benchmark/nsight_trace.py resources/shader_ball.gltf --ngfx /path/to/ngfx-mcp --mode RQ --out build/profile-rq

# Check expected graphics and memory frequencies on this machine during timing
python utils/benchmark/nsight_trace.py resources/shader_ball.gltf --ngfx /path/to/ngfx-mcp --fixed-clocks 1110 8801 --out build/clock-check
```

The [MCP guide](../../docs/mcp.md) explains how to inspect the timing windows and use the same
workload in Nsight Graphics. The comparison uses the Python standard library and an MCP-enabled build.

Compare two builds:

```bash
python utils/benchmark/benchmark.py headless-compare \
  utils/benchmark/output/headless_shader_ball_spp1.log \
  utils/benchmark/output/headless_shader_ball_spp1_candidate.log
```

## Convergence and OIDN comparison

`convergence.py` renders each build's own independently seeded reference, then measures
raw convergence and OIDN against that reference. It writes commands, binary hashes,
logs, images and timings per capture, plus `results.csv`, `results.json`, per-scene plots
and `report.html`, which embeds the two builds' OIDN captures side by side with their
error metrics. Completed captures resume automatically; incompatible settings require
a new output directory or `--rerun`. A failed scene is recorded and the remaining scenes
continue; the script returns nonzero if any failed. `--analyze-only` rebuilds the report
from completed captures without launching a renderer.

To add the current report layout and OIDN image previews to an already completed
benchmark, pull the latest script and regenerate the report from its saved results:

```powershell
python utils/benchmark/convergence.py --report-only --output-dir "D:\benchmark-results"
```

Use the directory containing `results.json` and the captured scene folders. This mode
rebuilds HTML, CSV and plots without invoking either renderer or checking their paths,
shader hashes or scene assets. It leaves the benchmark's pause marker unchanged.

```powershell
python utils/benchmark/convergence.py --dry-run
python utils/benchmark/convergence.py
# A short check, isolated from the full benchmark:
python utils/benchmark/convergence.py --scene-filter classroom --reference-spp 128 --checkpoints 1 64 --output-dir utils/benchmark/output/convergence_smoke
```

Dependencies: `numpy`, `Pillow`, `scikit-image`, `matplotlib`, `PyYAML` (Python 3.11 or newer).
Use `--help` for defaults and path overrides. The default glob selects the research
collection's extended glTF files recursively. Camera 0 must be instantiated in the scene.
Images preserve its aspect ratio, or the source resolution from `conversion.yaml`, with
a widescreen fallback; `--height` overrides it. The environment URI and intensity scale
in `conversion.yaml` take precedence, including maps shared in `scenes/common`. Otherwise
a neighboring environment map is loaded when present; without one, only authored
lights/emission illuminate the scene. Constant references are rejected.
Both builds run from their own executable directory with the same explicit tracing settings.

The full and half references share seed 1; raw checkpoints and OIDN use seed 0.
Half/full reference error is a noise-floor diagnostic, not subtracted from the metrics.
Errors are **display-space RGB** RMSE, MAE, PSNR and SSIM on fixed-exposure AgX PNGs in
[0,1], including 8-bit quantization. There is no per-image tone fitting. PNG is deliberate:
HDR export saves the raw accumulation even while OIDN is displayed. OIDN uses High
quality with albedo and normal guides against the same build's raw reference. This
measures convergence to each build's appearance, not physical accuracy. Exposure changes
the weighting of bright/dark errors, so keep it fixed throughout a comparison.

Each checkpoint is a separate process with fixed samples per frame. The time axis
estimates accumulation time from post-warmup headless throughput; a single-frame
capture has no such measurement and is omitted from that plot. The CSV also records
actual render-loop time including warmup and process time including loading/startup.
None isolates GPU shading cost. OIDN denoises halfway and at its final capture so the
halfway invocation's GPU timing confirms that the network ran; its time includes both
invocations. Keep binaries, runtime shader sources, scene
assets and GPU workload unchanged while running. The branch shader tree is hashed to
detect edits on resume; external scene buffers/textures and dependency shader trees
must also stay unchanged. A capped reference is a finite noisy estimate, not ground truth.

Analysis checks: `python -B -m unittest discover -s utils/benchmark/tests`.

### Pause between scenes

Create an empty file named `PAUSE` in the output directory while the batch runs. It
finishes the current scene's two builds, saves the report, then exits before starting
the next scene. The marker persists, so another invocation stays paused until you
explicitly resume. A scene already captured is reused. To do one unfinished scene at
a time:

```powershell
python utils/benchmark/convergence.py --resume --pause-after-scene
# Continue the remaining batch without stopping after each scene:
python utils/benchmark/convergence.py --resume
```

Ctrl+C stops immediately; completed captures remain usable, and an unfinished capture
is rerendered on the next invocation. This is useful if the laptop must suspend before
the current scene finishes.

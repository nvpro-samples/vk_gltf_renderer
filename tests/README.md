# Testing Framework

This directory contains the unit tests and benchmarks for the glTF renderer.

## Building Tests

Tests are **disabled by default** to keep the build clean. To enable them:

```bash
# Configure with testing enabled
cmake -B build -DBUILD_TESTING=ON

# Build everything including tests
cmake --build build

# Or build just the tests
cmake --build build --target vk_gltf_renderer_tests
cmake --build build --target vk_gltf_renderer_benchmarks
```

### Sample assets

Many tests load models from a [glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets)
checkout and **skip silently** (reported as passed/skipped, not failed) when it is absent. Point the
build at it with the `GLTF_SAMPLE_ASSETS_PATH` CMake cache variable; the configure summary prints the
value it picked up.

```bash
cmake -B build -DBUILD_TESTING=ON -DGLTF_SAMPLE_ASSETS_PATH=/path/to/glTF-Sample-Assets
```

The environment variable of the same name is only read when the cache entry does not exist yet, so
setting it after the first configure has no effect — pass `-D` (or delete the cache entry) instead.

### glTF 2.1 fixtures

No official sample asset uses glTF 2.1 yet, so `test_gltf_2_1.cpp` loads small files that
`tests/gltf_2_1/generate_fixtures.py` writes into the build tree. Only the script is committed; the
test build reruns it when it changes. This needs Python 3 at configure time, otherwise the 2.1 tests
skip. See [docs/gltf_2_1.md](../docs/gltf_2_1.md#5-test-fixtures).

## Running Tests

### Via CTest (recommended)
```bash
cd build
ctest -C Release --output-on-failure
```

> CTest runs the **unit tests** only (`vk_gltf_renderer_tests`, registered via
> `gtest_discover_tests`). The Google Benchmark microbenchmarks
> (`vk_gltf_renderer_benchmarks`) are not registered with CTest — run that executable directly
> (see [Running Benchmarks](#running-benchmarks)).

### Direct Execution

> Paths below assume a multi-config generator (Visual Studio). On single-config generators
> (Ninja/Makefiles, typical on Linux) the binaries are in `_bin/<Config>/` without the `.exe`
> suffix, e.g. `_bin/Release/vk_gltf_renderer_tests`.

```bash
# Run all tests
_bin/Release/vk_gltf_renderer_tests.exe

# Run with color output
_bin/Release/vk_gltf_renderer_tests.exe --gtest_color=yes

# Run specific test
_bin/Release/vk_gltf_renderer_tests.exe --gtest_filter=BasicTests.RoundTrip

# Run with verbose output
_bin/Release/vk_gltf_renderer_tests.exe --gtest_color=yes --gtest_print_time=1
```

### Interactivity Tests

`KHR_interactivity` behavior-graph engine tests (graph parsing/validation, flow scheduling,
node evaluation — see [docs/interactivity.md](../docs/interactivity.md)) are self-contained:
they build graphs directly as `tinygltf::Value` trees in-process, no GPU or scene file needed.

```bash
# Via ctest
ctest -C Release -R Interactivity --output-on-failure

# Directly
_bin/Release/vk_gltf_renderer_tests.exe --gtest_filter="Interactivity*"
```

The `ready` gate waits for a render pass to actually complete (`Resources::renderPassCount`, a
monotonic counter unaffected by dirty-flag resets) rather than the accumulation frame counter -
a scene whose graph writes a pointer every tick (e.g. `BowShooting.glb`'s permanent idle sway
animation) resets the accumulation counter every single frame, which used to make `ready` hang
forever.

### Render Tests (`tests/render/`)

The unit tests never render. Shader behavior is checked by Python scripts that write small glTF
scenes, render them with the built app in headless mode to a linear `.hdr`, and check the pixels.
They need a GPU, use only the Python standard library, and are not registered with CTest. Each one
exits non-zero on failure and leaves its scenes and images in the `--out` directory (default: the
system temp directory). Every check runs with both path-tracing techniques (`--ptTechnique`), since
each has its own shadow-ray implementation.

```bash
python tests/render/volume_scatter_punctual.py --exe _bin/Release/vk_gltf_renderer.exe
```

| Script | Verifies |
|---|---|
| `ray_offset.py` | A ray leaving a surface neither hits it again nor starts beyond what lies just above it: a 100 m ground quad keeps the shadow of a plate 0.5 mm over it (a step sized by the triangle once leaked light under it) and shows no self-shadowing, near the origin, 1 km away, tilted, scaled down 1000 times, and with its size in its vertices rather than its node's scale (without the hardware term of `safeOffsetRay`'s step, 45% of such a floor shadowed itself) |
| `caustics.py` | The beta caustics (docs/caustics.md): off is the default, a scene without casters is unchanged, a point light gains a caustic, a clear index-1 pane lights the floor like the open scene seen from under it (the splats) and from above it (the photon map), a wall lit through a pane lights the floor as the plain path tracer does (a second receiver), a glass ball's caustic looks the same through a pane as directly, the photons find two balls far apart; `--technique 1` runs the ray tracing pipeline, `--windowed` also changes the scene mid-run (opens a window) and checks no photons of before show |
| `emissive_texture.py` | Emissive textures as area lights, like flat ones: a checker-textured quad lights the floor like a flat quad of its mean radiance (the light sample and the BSDF hit weigh it alike), a white textured quad is as noisy as the same flat quad alone, beside a flat emitter and under the default sky and its sun, and the caustics treat a textured quad like the flat one over a floor under a clear pane (the photons carry the texture). Also checks clearcoat attenuation on visible and sampled emitters and on photons, plus unlit color seen through tinted transmission. |
| `volume_scatter_punctual.py` | Point, spot and directional lights light a `KHR_materials_scatter` medium through next-event estimation at the scatter point (their pdf is `DIRAC`, which a `pdf <= 0` guard used to drop), a spot aimed away leaves it dark, and the light-selection pdf is right (two half-intensity lights give the same image as one) |
| `volume_transmittance.py` | Light that crosses a `KHR_materials_volume` medium is attenuated by it: an emitter inside an absorbing medium is dimmed by `exp(-sigma_t d)`, seen from outside the medium and from inside it (emission used to be added before the medium in front of it, and a camera path started in clear air wherever the camera was), a camera outside a medium whose near wall is textured to no transmission sees no medium in front of it (the camera-medium probe once took the far wall for the near one), a surface and its point light inside one by the camera and shadow segments (a shadow ray did not know it started inside, nor attenuate its last segment), a fog with the same index as air receives comparable lighting from just inside and just outside its boundary (fixed samples per frame and a larger sample budget for this noisy pair), and an extinction given over a 0.2 mm `attenuationDistance` renders like the same extinction given over 1 m (a 1 mm floor once dropped all absorption of such media), and a lit fog scaled down to a fraction of a millimetre renders like the original (a fixed-length ray offset once skipped medium at every boundary, so small media came out brighter) |

### UI Scenario Scripts (`tests/ui/`) — currently dormant

Hover/select/UI interaction used to be scriptable end-to-end via a scripted UI-automation
integration, driving real ImGui widgets with `click`/`open`/`close`/`check`/`visible` and
screenshot capture. That integration has been pulled out of the app for now — the glue code and
its CLI parameters are gone — and is tracked as future work to reinstate. The scenario scripts
below remain in `tests/ui/` as reference for what the coverage was and should be again; they are
not runnable against the current build.

| Script | Verifies | Scene |
|---|---|---|
| `interactivity_panel.txt` | KHR_interactivity Interactivity window: Play/Pause/Reset, Variables/Send Event/Log sub-sections, Reset actually restarting the graph | `Tests/Interactivity/event/send_and_receive/glTF-Binary/send_and_receive.glb` (Khronos `glTF-Test-Assets-Interactivity`) |
| `animation_playback.txt` | `animation/start`/`stop`/`stopAt` clip playback driven end-to-end (real conformance scene's self-verifying `debug/log` checks), combined with the Interactivity window's Play/Pause/Reset | `Tests/Interactivity/animation/{start,stop,stopAt}/glTF-Binary/*.glb` (Khronos `glTF-Test-Assets-Interactivity`) |
| `select_ray_info.txt` | `event/onSelect`'s `selectionPoint`/`selectionRayOrigin` output sockets via a simulated ray-pick click (`pickrendernode`) - regression test for the fix where a real click's ray data never reached `notifyNodeSelected()` | `Tests/Interactivity/UserInteractions/eventOnSelect/glTF-Binary/eventOnSelect.glb` (Khronos `glTF-Test-Assets-Interactivity`) |
| `calculator.txt` | Clicking a digit button fires `event/onSelect` and correctly re-renders its digit-strip display - regression test for the fix where a `pointer/set`-only write to a texture-transform's `offset` dropped the baked-in `scale` | `Models/Calculator/glTF-Binary/Calculator.glb` (Khronos `glTF-Test-Assets-Interactivity`) |
| `bow_shooting.txt` | Aim -> draw -> release via three clicks on the same handle node, verifying the arrow actually launches - regression test for the fix where `pointer/set` writing a bool to any non-`/visible` path (e.g. `KHR_node_selectability/selectable`) silently failed and killed the whole shoot chain | `Models/BowShooting/glTF-Binary/BowShooting.glb` (Khronos `glTF-Test-Assets-Interactivity`) |
| `reclick_selection_during_play.txt` | Three consecutive clicks on the same node all re-fire `event/onSelect` while a graph is playing, instead of every other click being absorbed as a deselect - regression test for the editor's normal click-to-deselect toggle making click-driven interactivity feel like it needs "two clicks" | `Models/BowShooting/glTF-Binary/BowShooting.glb` (Khronos `glTF-Test-Assets-Interactivity`) |
| `editor_operations.txt` | Scene Browser Elements tab + Inspector: category tabs, Materials add/duplicate/rename/delete/undo/redo, material value edits, Nodes add/visibility/delete, sort/filter, Textures/Samplers/Images editing, primitive split/merge | A texture-rich scene, e.g. `DamagedHelmet.gltf` |

## Running Benchmarks

```bash
# Run all benchmarks
_bin/Release/vk_gltf_renderer_benchmarks.exe

# Run specific benchmark (substring match on the registered name, e.g. BM_SceneLoad_Simple)
_bin/Release/vk_gltf_renderer_benchmarks.exe --benchmark_filter=BM_SceneLoad

# Run with repetitions for statistical accuracy
_bin/Release/vk_gltf_renderer_benchmarks.exe --benchmark_repetitions=10
```

## Test Structure

```
tests/
├── CMakeLists.txt              # Test build configuration (authoritative list of test sources)
├── README.md                   # This file
├── test_main.cpp               # Test entry point
├── benchmark_main.cpp          # Benchmark entry point
├── test_basic.cpp              # Basic scene loading
├── test_roundtrip.cpp          # Load → save → reload fidelity
├── test_features_preserved.cpp # Features/extensions survive round-trip
├── test_model_primary.cpp      # Primary-model selection
├── test_basic_editing.cpp      # Node add/delete/duplicate editing
├── test_index_remapping_basic.cpp / _advanced.cpp # Index remapping after edits
├── test_dirty_flags_and_render_nodes.cpp # Dirty-flag → render-node sync
├── test_node_hierarchy_operations.cpp    # Reparent / hierarchy ops
├── test_children_order_preservation.cpp  # Child ordering stability
├── test_animation_and_validation.cpp     # Animation + scene validation
├── test_animation_update.cpp / test_compute_animation.cpp # CPU / GPU animation
├── test_error_paths.cpp        # Error handling
├── test_material_cache.cpp     # Material cache
├── test_extensions_metadata.cpp # Extension metadata
├── test_primitives.cpp         # Procedural primitives
├── test_interactivity_engine.cpp # KHR_interactivity graph parsing, flow scheduling, node eval
├── render/                     # GPU render checks driven by Python (see Render Tests)
└── common/
    ├── test_utils.hpp          # Test utilities header
    └── test_utils.cpp          # Test utilities implementation
```

> The list above is a snapshot; `tests/CMakeLists.txt` is the source of truth for
> which test files are built.

## Adding New Tests

### Unit Tests

1. Create a new test file (e.g., `test_mynewfeature.cpp`)
2. Add to `CMakeLists.txt`:
   ```cmake
   set(TEST_SOURCES
       ${TEST_COMMON_SOURCES}
       test_basic.cpp
       test_mynewfeature.cpp  # Add here
   )
   ```
3. Write tests using GoogleTest:
   ```cpp
   #include <gtest/gtest.h>
   #include "common/test_utils.hpp"
   
   TEST(MyFeature, BasicTest) {
       ASSERT_TRUE(true);
   }
   ```

### Benchmarks

Add to `benchmark_main.cpp`:
```cpp
static void BM_MyOperation(benchmark::State& state) {
    for (auto _ : state) {
        // Your code to benchmark
        benchmark::DoNotOptimize(result);
    }
}
BENCHMARK(BM_MyOperation);
```

## Visual Studio Organization

Test dependencies (GoogleTest, Benchmark) are organized into the `External/` folder in the Solution Explorer to keep the main project clean.

## Dependencies

- **GoogleTest v1.14.0** - Unit testing framework
- **Google Benchmark v1.8.3** - Performance benchmarking

Both are automatically downloaded via CMake FetchContent when `BUILD_TESTING=ON`.

## CI/CD Integration

For continuous integration, add to your workflow:

```yaml
- name: Configure with testing
  run: cmake -B build -DBUILD_TESTING=ON

- name: Build tests
  run: cmake --build build --config Release

- name: Run tests
  run: ctest --test-dir build -C Release --output-on-failure
```

## BSDF conformance tests

`tests/bsdf` checks the BSDF of `shaders/bsdf` (and the GGX table of the sibling `nvpro_core2`) against the glTF 2.0 specification on the CPU, without a GPU or a build: `python tests/bsdf/run_tests.py`. See [tests/bsdf/README.md](bsdf/README.md).

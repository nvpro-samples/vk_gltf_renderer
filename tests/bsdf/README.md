# BSDF conformance tests

Numerical tests of the BSDF against the glTF 2.0 specification (Appendix B and the `KHR_materials_*` extensions).
They compile the shader to C++ with `slangc` and run on the CPU: no GPU needed. Which clause of the specification
each check covers, and which clauses are not covered yet, is [CONFORMANCE.md](CONFORMANCE.md).

```bash
python tests/bsdf/run_tests.py        # all suites; needs slangc and a C++ compiler (clang++, g++ or c++) on PATH
python tests/bsdf/run_tests.py math   # one suite: table, math, compose, couple or sample
```

The suites check the BSDF as it ships, with the two compile-time switches of `bsdf_math.h.slang` on (`BSDF_MULTIPLE_SCATTERING`, `BSDF_DIFFUSE_COUPLING`:
they exist to measure the cost and the light of each piece, and the matrix does not describe the BSDF with one off).
The exit code is 0 when every check of every selected suite passes. MSVC `cl` is not supported; on Windows, use the `clang++`
that Visual Studio's C++ Clang tools install, from a Developer Command Prompt.

| Suite | Tests | Runs against |
|---|---|---|
| `math` | the closed-form building blocks of `shaders/bsdf/` (`bsdf_math.h.slang`, `bsdf_thin_film.h.slang`): GGX, Smith, visible-normal sampling, Fresnel, refraction, Charlie sheen, thin film, volume, dispersion, the shading frame | the specification's own formulas and GLSL, transcribed in `bsdf_math_test.slang` |
| `table` | the GGX table that nvpro_core2 bakes (`nvshaders/hdr_integrate_brdf.slang`, A + B), for 4 roughnesses and 4 views | the exact albedo of the specification's BRDF, by quadrature (`bsdf_table_test.slang`); `BSDF_SHADERS_DIR` points it at another copy of `nvshaders` |
| `compose` | the whole BSDF of `shaders/bsdf/bsdf.h.slang` with every material extension, for random (V, L) pairs and 31 presets | `spec_oracle.h.slang`, the specification as one function (Appendix B and the `KHR_materials_*` extensions), written from the texts |

| `couple` | the diffuse coupled to the specular (Kulla and Conty): for 3 values of F0, 5 roughnesses and 4 views, the albedo of the diffuse against `1 - E`, the furnace (diffuse + specular) against 1 and against the specification's `fresnel_mix`, reciprocity, and the fits of the average albedo | an exact table by quadrature over the half vectors (`exact_table.h.slang`) |
| `sample` | the sampler of `shaders/bsdf/bsdf_sample.h.slang` against its own evaluation, 29 presets, 4 views: per lobe, a 16 x 16 histogram of the sampled directions against the quadrature of the pdf, the share of samples not absorbed against the integral of the pdf, and the sampled weights against the integral of the lobe's value; the whole sampler against the integral of `evaluate`; the light-side plus BSDF-side MIS weights against the same integral; a mixture histogram for retroreflection; a white furnace; a furnace through a clear dielectric boundary (entering glass, leaving it, into water, between two media of the same index: reflection plus transmission is 1), and the delta of the same-index boundary; the rasterizer's light (`bsdf::ambient`) against the integral of the lobes in a white furnace with the albedos of the tables exact, and the direction each lobe looks its environment up along against the specification's recipe | the quadrature of the same functions (1800 x 288 cells, four times finer for sharp lobes) |

`compose` also checks the core material of `bsdf_core.h.slang` (`evaluateCore`, `sampleCore`) against the full BSDF with every extension off and no albedo tables: the same value, density, direction and weight for the same random numbers. The no-table setup disables the full BSDF's multiple-scattering and diffuse-coupling corrections.

`compose` must agree with the oracle on every preset. It was mutation-tested: 28 single-formula breaks of `bsdf.h.slang`, every one detected.

The `math` suite compares each function with a transcription of the specification text that shares no code with it
(`spec_` functions in the test), with a mathematical identity (a distribution's normalization, Snell's law), or with
a quadrature. It was mutation-tested: 23 single-formula breaks of the shader, every one detected. Tolerances are the
measured float32 noise with a margin and are never raised to make a check pass.

`scenes/make_glass_scene.py` writes a glTF of four panes of thin-walled glass in front of an emissive backdrop, for the rasterizer's screen-space
transmission: its docstring has the expected centre of each pane, from the path tracer and from the rasterizer. There is no automated image test for it yet
(CONFORMANCE.md, RAS-2 and RAS-3).

`scenes/check_furnace_sphere.py` renders a white dielectric sphere (metallic 0, roughness 0, 0.05, 0.3 and 1) in a uniform environment with the path tracer and checks
that it looks like the environment at every ring of the sphere, with a grey control sphere to prove the sphere is in the image. A rim brighter than the environment
is the diffuse and the specular adding up to more than 1 (what `fresnel_mix` did, CONFORMANCE.md CORE-16). It also puts a `KHR_materials_sheen` layer (color 0.5 and 1, roughness 0.2 to 1)
over the sphere: the layer takes light from the base and gives it back, so the sphere must stay as bright as the environment (the BSDF before the rewrite lost 18% to 58% of the light).
`python tests/bsdf/scenes/check_furnace_sphere.py [exe]`.

`scenes/make_furnace_scene.py` writes a glTF (metal and white dielectric spheres, roughness 0.2 to 1.0, optional clearcoat) for the
same furnace test with `vk_gltf_renderer`: plain white environment (`--envSystem 3 --plainColor 1 1 1`), clip tonemapper (`--tmMethod 2`),
`--gltfCamera 0`; the mean linear value of a metal sphere must be 1. Unlike the CPU tests, it reads the baked GGX table from a texture.

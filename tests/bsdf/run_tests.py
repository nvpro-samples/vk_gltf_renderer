#!/usr/bin/env python3
"""Builds and runs the BSDF conformance tests on the CPU.

Needs `slangc` and a GCC or clang style C++ compiler (clang++, g++ or c++) on PATH. MSVC `cl` is not supported; on Windows,
Visual Studio's "C++ Clang tools" provide clang++ (run from a Developer Command Prompt so it finds the MSVC headers and libraries).
Usage: python run_tests.py [suite ...]     suites: table, math, compose, couple, sample (default: all)
Exit code 0 when every check of every selected suite passes.

  table  bsdf_table_test.slang the GGX table that nvpro_core2 bakes (hdr_integrate_brdf.slang) against the exact albedo
         of the specification's BRDF
  math   bsdf_math_test.slang  shaders/bsdf/bsdf_math.h.slang and bsdf_thin_film.h.slang against the specification

tests/bsdf/CONFORMANCE.md traces every clause of the specification to the check that covers it.
"""
import os, shutil, subprocess, sys, tempfile

here = os.path.dirname(os.path.abspath(__file__))
# shaders of this repository
shaders = os.path.normpath(os.path.join(here, "..", "..", "shaders"))
# nvshaders of the sibling nvpro_core2 checkout (override with BSDF_SHADERS_DIR to test another copy): the GGX table baker
nvshaders = os.environ.get("BSDF_SHADERS_DIR") or os.path.normpath(os.path.join(here, "..", "..", "..", "nvpro_core2", "nvshaders"))

# name -> (slang file, host runner, include directories, extra C++ flags, macros defined for both compilers)
SUITES = {
    # the GGX table that nvpro_core2 bakes against the exact albedo of the specification's BRDF
    "table": ("bsdf_table_test.slang", "table_runner.cpp", [nvshaders], ["-ffast-math"], []),
    "math": ("bsdf_math_test.slang", "math_runner.cpp", [shaders], [], []),  # no fast-math: exact values and NaNs are checked
    # the whole specification oracle against the BSDF of shaders/bsdf
    "compose": ("bsdf_compose_test.slang", "compose_runner.cpp", [here, shaders], [], ["BSDF_NEW"]),
    # the coupling of the diffuse to the specular (Kulla and Conty): reciprocity, the furnace, the fits of the average albedo
    "couple": ("bsdf_couple_test.slang", "couple_runner.cpp", [here, shaders], [], []),
    # the sampler of the new BSDF against its own evaluation: density, albedo, mixture, MIS partition, furnace
    "sample": ("bsdf_sample_test.slang", "sample_runner.cpp", [here, shaders], [], []),
}


def run_suite(name):
    slang, runner, includes, cxxflags, macros = SUITES[name]
    print("######## suite %s (%s)" % (name, slang), flush=True)
    out = tempfile.mkdtemp(prefix="bsdf_test_%s_" % name)
    gen = os.path.join(out, name + ".cpp")
    exe = os.path.join(out, name + (".exe" if os.name == "nt" else ""))

    subprocess.check_call(["slangc", "-target", "cpp", "-entry", "computeMain", "-stage", "compute"]
                          + [a for i in includes for a in ("-I", i)] + ["-D" + m for m in macros]
                          + [os.path.join(here, slang), "-o", gen])
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        sys.exit("no C++ compiler found: put clang++, g++ or c++ on PATH (MSVC cl is not supported)")
    subprocess.check_call([cxx, "-std=c++17", "-O2"] + cxxflags + ["-D" + m for m in macros] +
                          ["-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH", "-D_MSVC_STL_DOOM_FUNCTION(mesg)=__builtin_trap()",
                           "-DBSDF_TEST_GENERATED=\"%s\"" % gen.replace("\\", "/"),
                           os.path.join(here, runner), "-o", exe])
    return subprocess.call([exe])


selected = sys.argv[1:] or list(SUITES)
for s in selected:
    if s not in SUITES:
        sys.exit("unknown suite '%s' (suites: %s)" % (s, ", ".join(SUITES)))
failed = [s for s in selected if run_suite(s) != 0]
if failed:
    print("FAILED suites: " + ", ".join(failed))
sys.exit(1 if failed else 0)

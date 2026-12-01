#!/usr/bin/env python3
"""Furnace check of a white dielectric sphere in the path tracer: metallic 0, roughness 0 (and a few more), uniform environment.

A white dielectric reflects exactly what arrives, so a sphere in a uniform environment must look like the environment at every angle:
the specular and the diffuse together never add up to more than 1 (energy conservation) nor less. With the specification's fresnel_mix
as the diffuse weight, a smooth sphere has a bright rim (about +30% at 3/4 of the way out), which is what the coupling of the diffuse to
the specular (bsdf::diffuseLeft, CONFORMANCE.md CORE-16) removes. The CPU suite `couple` proves the same for the BSDF alone; this runs the
renderer, with its baked table, its sampler and its light.

A KHR_materials_sheen layer over the white dielectric must leave it flat too: the layer takes light from the base (the albedo scaling) and
gives it back (the Charlie lobe), and the two balance. The BSDF before this rewrite lost 18% to 58% of the light here (sheen color 1,
roughness 1 to 0.2).

Usage: check_furnace_sphere.py [path/to/vk_gltf_renderer.exe] [--spp 256]
Exit code 0 when every roughness is flat to its tolerance. Needs numpy.
"""
import json, math, os, struct, subprocess, sys, tempfile
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
default_exe = os.path.normpath(os.path.join(here, "..", "..", "..", "_bin", "Release",
                                            "vk_gltf_renderer.exe" if os.name == "nt" else "vk_gltf_renderer"))
import argparse
parser = argparse.ArgumentParser(description="Furnace check of a white dielectric sphere in the path tracer")
parser.add_argument("exe", nargs="?", default=default_exe, help="the renderer (default: the Release build of this checkout)")
parser.add_argument("--spp", default="256", help="samples per pixel")
cli = parser.parse_args()
exe = os.path.abspath(cli.exe)  # the renderer runs in its own directory: a relative path would be looked up there
spp = cli.spp
ENV = 0.8  # the radiance of the environment

# roughness: tolerance on the median of a ring of the sphere against the environment. The smooth ones are tight (the rim is what the
# test is for); the rough ones lose about 2% to the single scattering of the diffuse lobe's table, so they have room
CASES = [(0.0, 0.01), (0.05, 0.01), (0.3, 0.015), (1.0, 0.04)]
# a sheen layer (color, roughness) over a white dielectric of roughness 0.5: flat to the noise (measured within 0.3% on the branch)
SHEEN_CASES = [(0.5, 0.5), (1.0, 0.5), (1.0, 0.2), (1.0, 1.0)]
SHEEN_TOLERANCE = 0.015
# a control: a grey sphere (base color 0.5) must come out darker than the environment, or the sphere is not in the image and the cases above
# prove nothing
CONTROL_ROUGHNESS = 0.3


def sphere(nlat=96, nlon=192):
    v, idx = [], []
    for i in range(nlat + 1):
        th = math.pi * i / nlat
        for j in range(nlon + 1):
            ph = 2 * math.pi * j / nlon
            v.append((math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)))
    for i in range(nlat):
        for j in range(nlon):
            a = i * (nlon + 1) + j
            b = a + nlon + 1
            idx += [a, a + 1, b, a + 1, b + 1, b]
    return np.array(v, dtype=np.float32), np.array(idx, dtype=np.uint32)


def write_scene(d, roughness, base=1.0, sheen=None):
    """sheen: None, or (sheenColor, sheenRoughness) of a KHR_materials_sheen layer"""
    pos, idx = sphere()
    blob = pos.tobytes() + pos.tobytes() + idx.tobytes()  # positions, normals (the same on a unit sphere), indices
    open(os.path.join(d, "s.bin"), "wb").write(blob)
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
         "nodes": [{"mesh": 0}, {"camera": 0, "translation": [0, 0, 6]}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
         "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [base, base, base, 1], "metallicFactor": 0.0, "roughnessFactor": roughness}}],
         "cameras": [{"type": "orthographic", "orthographic": {"xmag": 1.3, "ymag": 1.3, "znear": 1.0, "zfar": 50.0}}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": [-1, -1, -1], "max": [1, 1, 1]},
                       {"bufferView": 1, "componentType": 5126, "count": len(pos), "type": "VEC3"},
                       {"bufferView": 2, "componentType": 5125, "count": len(idx), "type": "SCALAR"}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes},
                         {"buffer": 0, "byteOffset": pos.nbytes, "byteLength": pos.nbytes},
                         {"buffer": 0, "byteOffset": 2 * pos.nbytes, "byteLength": idx.nbytes}],
         "buffers": [{"uri": "s.bin", "byteLength": len(blob)}]}
    if sheen:
        g["extensionsUsed"] = ["KHR_materials_sheen"]
        g["materials"][0]["extensions"] = {"KHR_materials_sheen": {"sheenColorFactor": [sheen[0]] * 3, "sheenRoughnessFactor": sheen[1]}}
    path = os.path.join(d, "s.gltf")
    json.dump(g, open(path, "w"))
    return path


def read_hdr(path):
    """Radiance .hdr, flat or run-length encoded, to a float array (h, w, 3)"""
    f = open(path, "rb")
    while f.readline().strip():  # the header ends with an empty line
        pass
    h, w = [int(x) for x in f.readline().split()[1::2]]
    out = np.zeros((h, w, 4), np.uint8)
    for y in range(h):
        head = f.read(4)
        if head[0] != 2 or head[1] != 2:  # flat
            out[y, 0] = list(head)
            out[y, 1:] = np.frombuffer(f.read(4 * (w - 1)), np.uint8).reshape(w - 1, 4)
            continue
        for c in range(4):
            x = 0
            while x < w:
                n = f.read(1)[0]
                if n > 128:
                    out[y, x:x + n - 128, c] = f.read(1)[0]
                    x += n - 128
                else:
                    out[y, x:x + n, c] = np.frombuffer(f.read(n), np.uint8)
                    x += n
    e = out[..., 3].astype(np.float32)
    return out[..., :3].astype(np.float32) * np.where(e > 0, np.ldexp(1.0, (e - 136).astype(np.int32)), 0.0)[..., None]


fails = 0
print("White dielectric sphere (metallic 0) in a uniform environment of %.2f: median of the rings, against the environment" % ENV)
for roughness, tol, base, sheen in ([(r, t, 1.0, None) for r, t in CASES] + [(0.5, SHEEN_TOLERANCE, 1.0, s) for s in SHEEN_CASES]
                                     + [(CONTROL_ROUGHNESS, None, 0.5, None)]):
    label = "roughness %.2f" % roughness + ("" if not sheen else ", sheen color %.1f roughness %.1f" % sheen)
    with tempfile.TemporaryDirectory() as d:
        scene = write_scene(d, roughness, base, sheen)
        out = os.path.join(d, "o.hdr")
        cmd = [exe, "--headless", "--vsync", "0", "--frames", "0", "--size", "400", "400", "--ptMaxSamples", spp, "--ptAdaptiveSampling", "0",
               "--dlssEnable", "0", "--optixEnable", "0", "--oidnEnable", "0", "--tmAutoExposure", "0", "--tmDither", "0",
               "--envSystem", "3", "--plainColor", str(ENV), str(ENV), str(ENV), "--gltfCamera", "0", "--scenefile", scene, "--output", out]
        subprocess.run(cmd, cwd=os.path.dirname(exe), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
        if not os.path.exists(out):
            print("  %s   no image: %s" % (label, " ".join(cmd)))
            fails += 1
            continue
        img = read_hdr(out).mean(axis=2)
    bg = float(np.median(img[:8, :8]))
    yy, xx = np.indices(img.shape)
    r = np.hypot(yy - 199.5, xx - 199.5) / (200.0 / 1.3)  # 1 at the silhouette
    rings = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.98)]
    dev = [float(np.median(img[(r >= lo) & (r < hi)])) / bg - 1.0 for lo, hi in rings]
    if tol is None:  # the control
        ok = dev[0] < -0.2
        print("  control (base color 0.5)   centre %+.3f of the environment   %s" % (dev[0], "ok: the sphere is in the image" if ok else "FAIL: no sphere in the image"))
        fails += 0 if ok else 1
        continue
    ok = bg > 0.5 * ENV * 0.99 and max(abs(x) for x in dev) < tol
    print("  %-42s background %.4f   rings %s   %s" % (label, bg, " ".join("%+.3f" % x for x in dev), "ok" if ok else "FAIL (tolerance %.3f)" % tol))
    fails += 0 if ok else 1
print("\n%s (%d failed cases)" % ("FAILED" if fails else "PASSED", fails))
sys.exit(1 if fails else 0)

#!/usr/bin/env python3
"""Writes furnace.gltf: two rows of spheres seen by an orthographic camera, for a white-furnace render.

Row 1: metal with baseColor 1 (F0 = 1, nothing absorbs light, a correct BRDF reflects everything: albedo 1).
Row 2: white dielectric. Columns: roughness 0.2, 0.5, 0.8, 1.0. Optional extra material fields: --coat (clearcoat factor).
Usage: make_furnace_scene.py out_dir [--coat 1.0]
"""
import json, math, os, struct, sys
import numpy as np

out = sys.argv[1]
coat = float(sys.argv[sys.argv.index("--coat") + 1]) if "--coat" in sys.argv else 0.0
os.makedirs(out, exist_ok=True)

def sphere(nlat=96, nlon=192):
    v, idx = [], []
    for i in range(nlat + 1):
        th = math.pi * i / nlat
        for j in range(nlon + 1):
            ph = 2 * math.pi * j / nlon
            v.append((math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)))
    for i in range(nlat):
        for j in range(nlon):
            a = i * (nlon + 1) + j; b = a + nlon + 1
            idx += [a, a + 1, b, a + 1, b + 1, b]
    return np.array(v, dtype=np.float32), np.array(idx, dtype=np.uint32)

pos, idx = sphere()
blob = pos.tobytes() + pos.tobytes() + idx.tobytes()  # positions, normals (same on a unit sphere), indices
open(os.path.join(out, "furnace.bin"), "wb").write(blob)
roughness = [0.2, 0.5, 0.8, 1.0]
materials, nodes = [], []
for row, metallic in enumerate([1.0, 0.0]):
    for col, r in enumerate(roughness):
        m = {"name": f"{'metal' if metallic else 'dielectric'} r={r}",
             "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": metallic, "roughnessFactor": r}}
        if coat > 0:
            m["extensions"] = {"KHR_materials_clearcoat": {"clearcoatFactor": coat, "clearcoatRoughnessFactor": 0.4}}
        materials.append(m)
        nodes.append({"mesh": 0, "material_index": len(materials) - 1,
                      "translation": [(col - 1.5) * 2.5, (0.5 - row) * 2.5, 0.0]})
meshes = [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": i}]} for i in range(8)]
gl_nodes = [{"mesh": i, "translation": n["translation"]} for i, n in enumerate(nodes)] + [{"camera": 0, "translation": [0, 0, 20]}]
g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(9))}],
     "nodes": gl_nodes, "meshes": meshes, "materials": materials,
     "cameras": [{"type": "orthographic", "orthographic": {"xmag": 5.0, "ymag": 2.5, "znear": 1.0, "zfar": 50.0}}],
     "accessors": [
         {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": [-1, -1, -1], "max": [1, 1, 1]},
         {"bufferView": 1, "componentType": 5126, "count": len(pos), "type": "VEC3"},
         {"bufferView": 2, "componentType": 5125, "count": len(idx), "type": "SCALAR"}],
     "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes},
                     {"buffer": 0, "byteOffset": pos.nbytes, "byteLength": pos.nbytes},
                     {"buffer": 0, "byteOffset": 2 * pos.nbytes, "byteLength": idx.nbytes}],
     "buffers": [{"uri": "furnace.bin", "byteLength": len(blob)}]}
if coat > 0:
    g["extensionsUsed"] = ["KHR_materials_clearcoat"]
json.dump(g, open(os.path.join(out, "furnace.gltf"), "w"))

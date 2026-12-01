#!/usr/bin/env python3
"""Writes a glTF for the rasterizer's screen-space transmission: four flat panes of thin-walled glass in front of a backdrop of radiance 0.5.

The backdrop is emissive (base color 0, no specular), so a correct render of a pane is the backdrop times the pane's tint and (1 - F), plus a
little reflection. Panes, left to right: clear (base color 1), tinted (0.85, 0.87, 0.09), half transmissive (transmission 0.5, base color 0.8)
and a rough tinted one (roughness 0.5). All are double-sided, as the glTF Sample Assets' transmission tests are.
Usage: make_glass_scene.py out.gltf     then render with the rasterizer (--renderSystem 1) and with the path tracer (--renderSystem 0),
--envSystem 1, --gltfCamera 0, and compare the centre of each pane. Expected (2026-11-22, std_env.hdr; path tracer, then rasterizer):
clear 0.489, 0.488; tinted 0.417 0.427 0.052, 0.416 0.426 0.053; half 0.390, 0.400; rough 0.308 0.315 0.044, 0.385 0.395 0.053 (the
screen sample only blurs, the rough BTDF also loses light to masking).
"""
import base64, json, math, struct, sys

OUT = sys.argv[1]


def quad(z, h):
    pos = [(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)]
    nor = [(0, 0, 1)] * 4
    return pos, nor, [0, 1, 2, 0, 2, 3]


buf = bytearray()
views, accs, meshes, nodes, mats = [], [], [], [], []


def add_mesh(pos, nor, idx, material):
    def view(data, target):
        off = len(buf)
        buf.extend(data)
        while len(buf) % 4:
            buf.append(0)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        return len(views) - 1

    pv = view(b"".join(struct.pack("<3f", *p) for p in pos), 34962)
    nv = view(b"".join(struct.pack("<3f", *p) for p in nor), 34962)
    iv = view(b"".join(struct.pack("<I", i) for i in idx), 34963)
    mn = [min(p[k] for p in pos) for k in range(3)]
    mx = [max(p[k] for p in pos) for k in range(3)]
    accs.append({"bufferView": pv, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": mn, "max": mx})
    accs.append({"bufferView": nv, "componentType": 5126, "count": len(nor), "type": "VEC3"})
    accs.append({"bufferView": iv, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
    meshes.append({"primitives": [{"attributes": {"POSITION": len(accs) - 3, "NORMAL": len(accs) - 2}, "indices": len(accs) - 1, "material": material}]})
    nodes.append({"mesh": len(meshes) - 1})


mats.append({"name": "backdrop", "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0, "roughnessFactor": 1}, "emissiveFactor": [0.5, 0.5, 0.5],
             "extensions": {"KHR_materials_specular": {"specularFactor": 0.0}}})
GLASS = [
    ("clear", [1.0, 1.0, 1.0, 1], 1.0, 0.0, 1.5),
    ("yellow", [0.85, 0.87, 0.09, 1], 1.0, 0.0, 1.5),
    ("half", [0.8, 0.8, 0.8, 1], 0.5, 0.0, 1.5),
    ("rough", [0.85, 0.87, 0.09, 1], 1.0, 0.5, 1.5),
]
for name, base, t, rough, ior in GLASS:
    mats.append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": base, "metallicFactor": 0, "roughnessFactor": rough}, "doubleSided": True,
                 "extensions": {"KHR_materials_transmission": {"transmissionFactor": t}, "KHR_materials_ior": {"ior": ior}}})
add_mesh(*quad(-3.0, 8.0), 0)
def small_quad(cx, cy, z, h):
    pos = [(cx - h, cy - h, z), (cx + h, cy - h, z), (cx + h, cy + h, z), (cx - h, cy + h, z)]
    return pos, [(0, 0, 1)] * 4, [0, 1, 2, 0, 2, 3]


for k in range(len(GLASS)):
    add_mesh(*small_quad(-1.8 + 1.2 * k, 0, 0.0, 0.5), 1 + k)

nodes.append({"camera": 0, "translation": [0, 0, 4.5]})
gltf = {
    "asset": {"version": "2.0"},
    "extensionsUsed": ["KHR_materials_specular", "KHR_materials_transmission", "KHR_materials_ior"],
    "scene": 0,
    "scenes": [{"nodes": list(range(len(nodes)))}],
    "nodes": nodes,
    "meshes": meshes,
    "materials": mats,
    "accessors": accs,
    "bufferViews": views,
    "buffers": [{"byteLength": len(buf), "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(buf)).decode()}],
    "cameras": [{"type": "perspective", "perspective": {"yfov": 0.5, "znear": 0.1, "zfar": 100, "aspectRatio": 16 / 9}}],
}
json.dump(gltf, open(OUT, "w"))
print("wrote", OUT)

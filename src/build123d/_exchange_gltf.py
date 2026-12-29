"""
glTF 2.0 / GLB writer of the faber backend of build123d (upstream uses OCCT's RWGltf_CafWriter).

Written as OCCT writes it for build123d: one glTF node per node of the build123d tree in pre-order (so
upstream's material injection, which addresses nodes by pre-order index, applies unchanged), the root rotated
from build123d's +Z up to glTF's +Y up, each child carrying its location as translation / rotation / scale,
one mesh per part with one primitive per face (POSITION, NORMAL, TEXCOORD_0 from the surface parameters,
indices), lengths in metres, one material per colour (sRGB colour converted to linear, alpha as opacity,
double sided). Names are UTF-8.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import json
import math
import os
import struct
from os import fsdecode
from typing import Any

from build123d._exchange_common import face_meshes, loc_matrix, local_node, tree_children


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _quat(m) -> tuple[list[float], list[float], list[float]]:
    """(translation, rotation xyzw, scale) of a 3x4 similarity."""
    t = [m[0][3], m[1][3], m[2][3]]
    s = math.sqrt(m[0][0] ** 2 + m[1][0] ** 2 + m[2][0] ** 2) or 1.0
    r = [[m[i][j] / s for j in range(3)] for i in range(3)]
    tr = r[0][0] + r[1][1] + r[2][2]
    if tr > 0:
        q = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * q, (r[2][1] - r[1][2]) / q, (r[0][2] - r[2][0]) / q, (r[1][0] - r[0][1]) / q
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        q = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2
        w, x, y, z = (r[2][1] - r[1][2]) / q, 0.25 * q, (r[0][1] + r[1][0]) / q, (r[0][2] + r[2][0]) / q
    elif r[1][1] > r[2][2]:
        q = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2
        w, x, y, z = (r[0][2] - r[2][0]) / q, (r[0][1] + r[1][0]) / q, 0.25 * q, (r[1][2] + r[2][1]) / q
    else:
        q = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2
        w, x, y, z = (r[1][0] - r[0][1]) / q, (r[0][2] + r[2][0]) / q, (r[1][2] + r[2][1]) / q, 0.25 * q
    return t, [x, y, z, w], [s, s, s]


def _mul34(a, b):
    out = []
    for i in range(3):
        row = [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        row.append(sum(a[i][k] * b[k][3] for k in range(3)) + a[i][3])
        out.append(row)
    return out


_Y_UP = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0]]   # rotation -90 deg about X


class _Buffer:
    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def _view(self, raw: bytes, target: int, stride: int | None = None) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        v = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw), "target": target}
        if stride:
            v["byteStride"] = stride
        self.data.extend(raw)
        self.views.append(v)
        return len(self.views) - 1

    def vec(self, values: list, n: int, minmax: bool = False) -> int:
        raw = struct.pack(f"<{len(values) * n}f", *[float(c) for v in values for c in v])
        acc: dict[str, Any] = {"bufferView": self._view(raw, 34962, 4 * n), "byteOffset": 0, "componentType": 5126,
                               "count": len(values), "type": "VEC3" if n == 3 else "VEC2"}
        if minmax:
            acc["min"] = [min(v[i] for v in values) for i in range(n)]
            acc["max"] = [max(v[i] for v in values) for i in range(n)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def indices(self, tris: list, count: int) -> int:
        flat = [i for t in tris for i in t]
        if count < 65536:
            raw, ct = struct.pack(f"<{len(flat)}H", *flat), 5123
        else:
            raw, ct = struct.pack(f"<{len(flat)}I", *flat), 5125
        acc = {"bufferView": self._view(raw, 34963), "byteOffset": 0, "componentType": ct, "count": len(flat),
               "type": "SCALAR"}
        self.accessors.append(acc)
        return len(self.accessors) - 1


def write_gltf(to_export, file_path, unit_name: str, binary: bool, linear_deflection: float,
               angular_deflection: float) -> bool:
    from build123d.build_constants import UNITS_PER_METER
    from build123d.build_enums import Unit

    to_m = 1.0 / UNITS_PER_METER[Unit[unit_name]]         # metres per model unit
    buf = _Buffer()
    nodes: list[dict] = []
    meshes: list[dict] = []
    materials: list[dict] = []
    mat_index: dict[tuple, int] = {}

    def material(color) -> int | None:
        if color is None:
            return None
        r, g, b, a = tuple(color)
        key = (r, g, b, a)
        if key not in mat_index:
            mat_index[key] = len(materials)
            materials.append({"name": f"mat_{len(materials)}",
                              "pbrMetallicRoughness": {"baseColorFactor": [_srgb_to_linear(r), _srgb_to_linear(g),
                                                                           _srgb_to_linear(b), float(a)]},
                              "doubleSided": True})
        return mat_index[key]

    def visit(shape, inherited_color, is_root: bool) -> int | None:
        idx = len(nodes)
        node: dict[str, Any] = {}
        nodes.append(node)
        m = loc_matrix(shape.location)
        if is_root:
            m = _mul34(_Y_UP, m)
        t, q, s = _quat(m)
        if any(abs(c) > 1e-15 for c in t):
            node["translation"] = [c * to_m for c in t]
        if any(abs(a - b) > 1e-12 for a, b in zip(q, (0.0, 0.0, 0.0, 1.0))):
            node["rotation"] = q
        if any(abs(c - 1.0) > 1e-12 for c in s):
            node["scale"] = s
        color = shape.color if shape.color is not None else inherited_color
        kids = tree_children(shape)
        if kids:
            node["children"] = [c for c in (visit(k, color, False) for k in kids) if c is not None]
        else:
            from build123d.topology import Compound

            local = Compound(local_node(shape)) if not shape.is_empty else None
            prims = []
            mat = material(color)
            for fm in (face_meshes(local, linear_deflection) if local is not None else []):
                if fm is None:
                    continue
                pos = [[c * to_m for c in p] for p in fm.positions]
                prim: dict[str, Any] = {"attributes": {"POSITION": buf.vec(pos, 3, True),
                                                       "NORMAL": buf.vec(fm.normals, 3),
                                                       "TEXCOORD_0": buf.vec(fm.uvs, 2)},
                                        "indices": buf.indices(fm.triangles, len(pos)), "mode": 4}
                if mat is not None:
                    prim["material"] = mat
                prims.append(prim)
            if prims:
                node["mesh"] = len(meshes)
                meshes.append({"name": shape.label or "", "primitives": prims})
        if shape.label:
            node["name"] = shape.label
        return idx

    visit(to_export, None, True)
    gltf: dict[str, Any] = {"asset": {"generator": "build123d", "version": "2.0"}, "scene": 0,
                            "scenes": [{"nodes": [0]}], "nodes": nodes}
    if meshes:
        gltf["meshes"] = meshes
    if materials:
        gltf["materials"] = materials
    while len(buf.data) % 4:
        buf.data.append(0)
    gltf["accessors"] = buf.accessors
    gltf["bufferViews"] = buf.views
    path = fsdecode(file_path)
    if binary:
        gltf["buffers"] = [{"byteLength": len(buf.data)}]
        js = json.dumps(gltf, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        js += b" " * ((4 - len(js) % 4) % 4)
        total = 12 + 8 + len(js) + 8 + len(buf.data)
        out = struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
        out += struct.pack("<II", len(buf.data), 0x004E4942) + bytes(buf.data)
        with open(path, "wb") as f:
            f.write(out)
    else:
        bin_name = os.path.splitext(os.path.basename(path))[0] + ".bin"
        gltf["buffers"] = [{"byteLength": len(buf.data), "uri": bin_name}]
        with open(os.path.join(os.path.dirname(path), bin_name), "wb") as f:
            f.write(bytes(buf.data))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(gltf, f, ensure_ascii=False, indent=1)
    return True

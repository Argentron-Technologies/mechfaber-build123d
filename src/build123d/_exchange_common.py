"""
Shared helpers of the faber backend's exchange modules (STEP, glTF, OBJ, STL, 3MF).

- the export tree: build123d's anytree assembly (a Compound with children is an assembly whose children are
  placed by their own ``location`` relative to it), walked as upstream's XDE document builder walks it;
- a node's geometry in its own frame (its location taken off), so writers can keep the placement as a
  transform, as OCCT's XDE writers do;
- per-face tessellation by the active kernel (one mesh per face, oriented outward) with per-vertex normals
  and surface-parameter UVs;
- writing bytes to a path or a binary stream.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math
import os
from os import PathLike, fsdecode
from typing import Any, Iterator, Optional

from build123d._knodes import CompoundNode, Node


# --------------------------------------------------------------------------------------------- output


def is_path(file_path: Any) -> bool:
    return isinstance(file_path, (str, bytes, PathLike))


# --------------------------------------------------------------------------------------------- transforms


def loc_matrix(loc) -> list[list[float]]:
    """Column-vector 3x4 rows of a build123d Location ([R | t])."""
    m = loc.wrapped.Transformation().m
    return [list(m[0][:4]), list(m[1][:4]), list(m[2][:4])]


def is_identity(m: list[list[float]], tol: float = 1e-12) -> bool:
    return all(abs(m[i][j] - (1.0 if i == j else 0.0)) <= tol for i in range(3) for j in range(4))


def local_node(shape) -> Node:
    """The shape's node in its own frame: its location taken off (shape.location is the placement applied
    since it was made, so this is the shape as it was before being placed)."""
    from build123d.topology import _bridge

    node = shape.wrapped
    loc = getattr(node, "loc", None)
    if loc is None or _bridge.is_identity(loc):
        return node
    return _bridge.transform_node(node, loc.Inverted())


# --------------------------------------------------------------------------------------------- the tree


def default_name(shape) -> str:
    """The name OCCT's XDE gives an unnamed shape: its TopoDS type in capitals."""
    from build123d.topology import Compound

    if isinstance(shape, Compound):
        return "COMPOUND"
    kind = getattr(shape.wrapped, "kind", "") if not shape.is_empty else ""
    return (kind or type(shape).__name__).upper()


def effective_names(to_export, auto_naming: bool) -> dict[int, str]:
    """Display name of every node of the tree under ``to_export`` (keyed by id): its label; with auto_naming
    an unlabeled node inherits its nearest labeled ancestor's name, and that label and every node inheriting
    it are numbered from 0 ("box-0", "box-1") so every product has a name of its own (upstream _create_xde)."""
    from anytree import PreOrderIter

    shared: set[int] = set()
    if auto_naming:
        source: dict[int, Any] = {}
        for node in PreOrderIter(to_export):
            parent = None if node is to_export else node.parent
            above = source.get(id(parent)) if parent is not None else None
            source[id(node)] = node if node.label else above
            if not node.label and above is not None:
                shared.add(id(above))
    name_map: dict[int, str] = {}
    numbered: dict[str, int] = {}
    out: dict[int, str] = {}
    for node in PreOrderIter(to_export):
        if node.is_empty:
            continue
        parent = None if node is to_export else node.parent
        inherited = name_map.get(id(parent), "") if parent is not None else ""
        name_map[id(node)] = node.label or inherited
        node_name = node.label
        if auto_naming and (id(node) in shared or (not node_name and inherited)):
            index = numbered.get(name_map[id(node)], 0)
            node_name = f"{name_map[id(node)]}-{index}"
            numbered[name_map[id(node)]] = index + 1
        out[id(node)] = node_name or ""
    return out


def tree_children(node) -> list:
    """The non-empty children of an assembly node."""
    return [c for c in node.children if not c.is_empty]


def effective_color(node, stop=None):
    """A node's colour, else its nearest ancestor's (up to and including ``stop``)."""
    n = node
    while n is not None:
        if n.color is not None:
            return n.color
        if n is stop:
            break
        n = n.parent
    return None


# --------------------------------------------------------------------------------------------- tessellation


def chord_for(shape, tolerance: float, relative: bool = False) -> float:
    """The kernel's chord tolerance for an OCCT-style linear deflection (relative: a fraction of the size)."""
    tol = float(tolerance)
    if relative:
        bb = shape.bounding_box()
        size = max(bb.size.X, bb.size.Y, bb.size.Z)
        tol *= max(size, 1e-9)
    return max(tol, 1e-5)


class FaceMesh:
    """One face's triangulation: positions, outward-oriented triangles, normals, UVs normalised to [0, 1] and
    the face's physical extent along u and v (for atlas packing)."""

    __slots__ = ("positions", "triangles", "normals", "uvs", "arc_w", "arc_h")

    def __init__(self, positions, triangles, normals, uvs, arc_w, arc_h):
        self.positions, self.triangles, self.normals, self.uvs = positions, triangles, normals, uvs
        self.arc_w, self.arc_h = arc_w, arc_h


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    n = math.sqrt(_dot(a, a)) or 1.0
    return (a[0] / n, a[1] / n, a[2] / n)


def _perp(n):
    ref = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    return _unit(_cross(ref, n))


def _frame(origin, axis, x_axis):
    z = _unit(axis)
    x = x_axis if x_axis is not None else _perp(z)
    x = _unit(_sub(x, tuple(_dot(x, z) * c for c in z)))
    y = _cross(z, x)
    return origin, x, y, z


def _unwrap(angles: list[float]) -> list[float]:
    """Angles brought into one continuous range around their circular mean."""
    if not angles:
        return angles
    s = sum(math.sin(a) for a in angles)
    c = sum(math.cos(a) for a in angles)
    mean = math.atan2(s, c)
    out = []
    for a in angles:
        d = (a - mean + math.pi) % (2 * math.pi) - math.pi
        out.append(mean + d)
    return out


def _raw_surface(body: Any, index: int) -> tuple:
    """(kind code, numbers, sense) of face ``index``'s surface in the kernel's own layout (face_surfaces)"""
    d = body._shape.face_surfaces()
    off = d["data_offsets"].tolist()
    return (int(d["kind"][index]), [float(x) for x in d["data"][off[index]:off[index + 1]]], True)


def surface_uvs(surface: Any, positions: list) -> tuple[list[tuple[float, float]], float, float]:
    """Raw (u, v) parameters of points on an analytic kernel surface (mechfaber_cad_kernel types), and the face's physical
    extent along u and v (the arc lengths of the iso curves through the middle of its parameter range). A
    free-form surface gives (None, None, None): its parameters come from the kernel (free_form_uvs)."""
    name = type(surface).__name__
    P = positions
    if name == "Plane":
        o, x, y, _ = _frame(surface.origin, surface.normal, None)
        uv = [(_dot(_sub(p, o), x), _dot(_sub(p, o), y)) for p in P]
        return uv, None, None
    if name in ("Cylinder", "Cone", "Torus"):
        o, x, y, z = _frame(surface.origin, surface.axis, surface.x_axis)
        rel = [_sub(p, o) for p in P]
        us = _unwrap([math.atan2(_dot(r, y), _dot(r, x)) for r in rel])
        h = [_dot(r, z) for r in rel]
        if name == "Cylinder":
            uv = list(zip(us, h))
            du = (max(us) - min(us)) if us else 0.0
            return uv, surface.radius * du, (max(h) - min(h)) if h else 0.0
        if name == "Cone":
            ca = math.cos(surface.semi_angle) or 1.0
            vs = [hh / ca for hh in h]
            uv = list(zip(us, vs))
            vc = (max(vs) + min(vs)) / 2 if vs else 0.0
            du = (max(us) - min(us)) if us else 0.0
            return uv, abs(surface.radius + vc * math.sin(surface.semi_angle)) * du, (max(vs) - min(vs)) if vs else 0.0
        rho = [math.hypot(_dot(r, x), _dot(r, y)) for r in rel]
        vs = _unwrap([math.atan2(hh, rr - surface.major) for hh, rr in zip(h, rho)])
        uv = list(zip(us, vs))
        vc = (max(vs) + min(vs)) / 2 if vs else 0.0
        du = (max(us) - min(us)) if us else 0.0
        dv = (max(vs) - min(vs)) if vs else 0.0
        return uv, (surface.major + surface.minor * math.cos(vc)) * du, surface.minor * dv
    if name == "Sphere":
        o, x, y, z = _frame(surface.centre, surface.axis or (0.0, 0.0, 1.0), surface.x_axis)
        rel = [_sub(p, o) for p in P]
        us = _unwrap([math.atan2(_dot(r, y), _dot(r, x)) for r in rel])
        r_ = surface.radius or 1.0
        vs = [math.asin(max(-1.0, min(1.0, _dot(r, z) / r_))) for r in rel]
        uv = list(zip(us, vs))
        vc = (max(vs) + min(vs)) / 2 if vs else 0.0
        du = (max(us) - min(us)) if us else 0.0
        dv = (max(vs) - min(vs)) if vs else 0.0
        return uv, r_ * math.cos(vc) * du, r_ * dv
    return None, None, None


_ANALYTIC = ("Plane", "Cylinder", "Cone", "Torus", "Sphere")


def free_form_uvs(definition: tuple, positions: list) -> list[tuple[float, float]]:
    """The kernel's own (u, v) of points on a free-form surface (ICadKernel.surface_uv, each point on its own:
    the chained mode can settle on a wrong boundary point after a jump in the mesh order). ``definition``:
    (kind, numbers, sense) as face_surfaces gives it."""
    if not positions:
        return []
    from mechfaber_cad_kernel import _native

    from build123d.topology import _bridge

    uv = _native.FlatFrame.surface_uv(_bridge.NK(), definition, [tuple(p) for p in positions], chain=False)
    return [(float(u), float(v)) for u, v in uv.tolist()]


def _vertex_normals(positions, triangles):
    acc = [[0.0, 0.0, 0.0] for _ in positions]
    for a, b, c in triangles:
        n = _cross(_sub(positions[b], positions[a]), _sub(positions[c], positions[a]))
        for i in (a, b, c):
            acc[i][0] += n[0]
            acc[i][1] += n[1]
            acc[i][2] += n[2]
    return [_unit(tuple(v)) if any(v) else (0.0, 0.0, 1.0) for v in acc]


def _outward(face, pos, tris):
    """The face's triangles turned to face the way the face does in its shape (a face taken out of a solid
    as a sheet may come back facing its surface's own way)."""
    from build123d.topology import _bridge

    best, area = None, 0.0
    for t in tris:
        n = _cross(_sub(pos[t[1]], pos[t[0]]), _sub(pos[t[2]], pos[t[0]]))
        a = _dot(n, n)
        if a > area:
            best, area = (t, n), a
    if best is None:
        return tris
    t, n = best
    c = tuple((pos[t[0]][k] + pos[t[1]][k] + pos[t[2]][k]) / 3.0 for k in range(3))
    out = _bridge.surface_normal(face.wrapped, c)
    if _dot(out, n) < 0.0:
        return [(a, c_, b) for a, b, c_ in tris]
    return tris


def _split_body_mesh(P, chord):
    """([(positions, triangles)] per face, face infos) of a body's mesh split by its faces (the tessellation
    says which face each triangle belongs to; a face it gave no triangles has none)."""
    from build123d.topology import _kbody

    m = _kbody.mesh(P, chord)
    nf = len(P._faces)
    faces = [_kbody.face_info(P, i) for i in range(nf)]
    per: list = [[] for _ in range(nf)]
    for t, f in zip(m.triangles, m.tri_face.tolist()):
        if 0 <= f < nf:
            per[f].append(t)
    out = []
    for ts in per:
        used = sorted({i for t in ts for i in t})
        local = {g: k for k, g in enumerate(used)}
        out.append(([tuple(float(c) for c in m.positions[g]) for g in used],
                    [(local[a], local[b], local[c]) for a, b, c in ts]))
    return out, faces


def face_meshes(shape, tolerance: float, relative: bool = False) -> list[Optional[FaceMesh]]:
    """One FaceMesh per face of the shape (None for a face the kernel produced no triangles for)."""
    from build123d.geometry import TOLERANCE
    from build123d.topology import _bridge

    chord = chord_for(shape, tolerance, relative)
    out: list[Optional[FaceMesh]] = []
    split_cache: dict[int, Any] = {}
    for face in shape.faces():
        node = face.wrapped
        got = None
        # the whole body is meshed once (its faces' meshes then meet edge to edge: watertight) and split back
        # into its faces; a lone face is meshed on its own
        P = getattr(node, "body", None)
        if P is not None and len(getattr(P, "_faces", ())) > 1:
            key = id(P)
            if key not in split_cache:
                split_cache[key] = _split_body_mesh(P, chord)
            parts = split_cache[key]
            if node.index < len(parts[0]):
                pos, tris = parts[0][node.index]
                surf = parts[1][node.index].surface
                got = (pos, tris, surf, (lambda P=P, i=node.index: _raw_surface(P, i)))
        if got is None:
            body = _bridge.face_sheet(node)
            m = _bridge._kbody.mesh(body, chord)
            pos = [tuple(float(c) for c in p) for p in m.positions]
            tris = [tuple(int(i) for i in t) for t in m.triangles]
            surf = _bridge._kbody.face_info(body, 0).surface
            raw = (lambda body=body: _raw_surface(body, 0))
            if pos and tris:
                tris = _outward(face, pos, tris)
        else:
            pos, tris, surf, raw = got
        if not pos or not tris:
            out.append(None)
            continue
        rawdef = raw
        raw, arc_w, arc_h = surface_uvs(surf, pos)
        if raw is None and surf is not None and type(surf).__name__ not in _ANALYTIC:
            # free-form: the kernel inverts its own surface
            raw = free_form_uvs(rawdef(), pos)
        if raw is None:                       # no surface parameters for this face: zero UVs, a unit island
            out.append(FaceMesh(pos, tris, _vertex_normals(pos, tris), [(0.0, 0.0)] * len(pos), 1.0, 1.0))
            continue
        us = [u for u, _ in raw]
        vs = [v for _, v in raw]
        u0, u1, v0, v1 = min(us), max(us), min(vs), max(vs)
        du = (u1 - u0) if (u1 - u0) >= TOLERANCE else 1.0
        dv = (v1 - v0) if (v1 - v0) >= TOLERANCE else 1.0
        if arc_w is None:
            arc_w = u1 - u0
        if arc_h is None:
            arc_h = v1 - v0
        if arc_w < TOLERANCE:
            arc_w = 1.0
        if arc_h < TOLERANCE:
            arc_h = 1.0
        uvs = [((u - u0) / du, (v - v0) / dv) for u, v in raw]
        out.append(FaceMesh(pos, tris, _vertex_normals(pos, tris), uvs, arc_w, arc_h))
    return out


def pack_atlas(meshes: list[FaceMesh], atlas_gutter: float) -> None:
    """Pack per-face [0, 1] UVs into one atlas, each island sized by the face's physical extent (upstream's
    tessellate_with_uvs)."""
    from build123d.geometry import TOLERANCE
    from build123d.pack_utils import _pack2d

    if not meshes:
        return
    ranges = [{"w": m.arc_w, "h": m.arc_h} for m in meshes]
    positions = _pack2d(ranges, width_fn=lambda r: r["w"], length_fn=lambda r: r["h"])
    pack_w = max(x + r["w"] for (x, _), r in zip(positions, ranges))
    pack_h = max(y + r["h"] for (_, y), r in zip(positions, ranges))
    scale = max(pack_w, pack_h)
    if scale < TOLERANCE:
        scale = 1.0
    inv = 1.0 / scale
    for (px, py), r, m in zip(positions, ranges, meshes):
        bw, bh = r["w"] * inv, r["h"] * inv
        gu, gv = min(atlas_gutter, bw * 0.5), min(atlas_gutter, bh * 0.5)
        bx, by = px * inv + gu, py * inv + gv
        bw -= 2.0 * gu
        bh -= 2.0 * gv
        m.uvs = [(u * bw + bx, v * bh + by) for u, v in m.uvs]


def tessellate_with_uvs(shape, tolerance: float, angular_tolerance: float = 0.1, atlas_packing: bool = True,
                        atlas_gutter: float = 0.0):
    """Shape.tessellate_with_uvs on the active kernel: (vertices, triangles, normals, uvs)."""
    from build123d.geometry import Vector

    if shape.is_empty:
        raise ValueError("Cannot tessellate an empty shape")
    meshes = [m for m in face_meshes(shape, tolerance) if m is not None]
    if atlas_packing:
        pack_atlas(meshes, atlas_gutter)
    verts: list = []
    tris: list = []
    normals: list = []
    uvs: list = []
    for m in meshes:
        off = len(verts)
        verts.extend(Vector(*p) for p in m.positions)
        normals.extend(Vector(*n) for n in m.normals)
        uvs.extend((float(u), float(v)) for u, v in m.uvs)
        tris.extend((a + off, b + off, c + off) for a, b, c in m.triangles)
    return verts, tris, normals, uvs


def mesh_shape(positions, triangles, tol: float = 1e-6):
    """A build123d shape from a triangle mesh, by the active kernel's mesh import (ICadKernel.mesh_to_shape:
    corners welded, needles and open T-junctions split, as OCCT's sewing tolerates them; one planar face per
    triangle, sewn, as 0.14's mesh import): a closed mesh gives a Solid (or a Compound of Solids), an open one a
    Shell sewn from its facets (a Face when it is one facet)."""
    from mechfaber_cad_kernel.errors import KernelError

    from build123d._knodes import FaceNode, ShellNode, SolidNode
    from build123d.topology import Compound, Face, Shell, Solid, _bridge

    try:
        shape, solid, faces, _kept = _bridge.NK().mesh_to_shape(positions, triangles, max(tol, 1e-12))
    except KernelError as e:
        if getattr(e, "code", "") == "Empty":
            raise ValueError("the mesh has no valid triangles") from None
        raise ValueError(f"the mesh could not be made into a shape: {e}") from None
    if solid:
        P = _bridge.Part(shape)
        parts = _bridge.body_solids(P) or [P]
        shapes = [Solid(SolidNode(q)) for q in parts]
        return shapes[0] if len(shapes) == 1 else Compound(shapes)
    S = _bridge.Sheet(shape)
    if faces == 1:
        return Face(FaceNode(S, 0))
    return Shell(ShellNode(S))



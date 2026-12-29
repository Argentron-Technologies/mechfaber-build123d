"""
Intersections, touches and sections of build123d shapes on the faber backend.

Upstream spreads these over Vertex / Mixin1D / Mixin2D / Mixin3D / Compound ``_intersect`` methods built on
OCCT's BRepAlgoAPI_Common / Section and BRepExtrema. Here one module answers by the operands' dimensions,
so every class gets the same semantics without its own override; the geometry is the active kernel's
(ICadKernel ``clip_curve`` / ``face_intersections`` / ``distances``):

* solid ∩ solid, sheet ∩ solid: the kernel's booleans (a sheet cut or intersected by a solid is a sheet)
* coplanar faces: the exact 2D slab booleans (_bridge.faces_boolean)
* faces that cross: ``face_intersections`` (the curves where their surfaces meet, clipped to both faces)
* a curve against anything: ``clip_curve`` (the parts on / in the other shape, and the isolated points
  where it meets it)

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math
from typing import Any

from mechfaber_cad_kernel.errors import EMPTY as _EMPTY

from build123d._knodes import CompoundNode, EdgeNode, FaceNode, VertexNode
from build123d._knodes import leaves as _leaves
from build123d.geometry import Vector

from . import _bridge as kb_

_DIM = {"vertex": 0, "edge": 1, "wire": 1, "face": 2, "shell": 2, "solid": 3}
_TOL = 1e-6


def _dim(shape: Any):
    dims = {_DIM[l.kind] for l in _leaves(shape.wrapped)}
    return max(dims) if dims else None


# ----------------------------------------------------------------------------- kernel targets


def _pieces(edge: EdgeNode) -> list:
    """An edge's pieces in ICadKernel's layouts"""
    return [(k, list(v)) for k, v in edge.pieces]


def _edges_of(leaf) -> list[EdgeNode]:
    return [leaf] if leaf.kind == "edge" else list(leaf.edges)


def _target(node):
    """A leaf as a clip_curve / distances target"""
    k = node.kind
    if k == "vertex":
        return ("point", tuple(node.p))
    if k in ("edge", "wire"):
        return ("curves", [_pieces(e) for e in _edges_of(node)])
    if k == "face":
        return ("faces", node.body._shape, [node.index])
    if k == "shell":
        return ("faces", node.body._shape, [])
    return ("solid", node.body._shape)


def _dist_to(node, p) -> float:
    """Distance from a point to a leaf (a solid: to its boundary)"""
    if node.kind == "vertex":
        return math.dist(node.p, p)
    t = _target(node)
    if t[0] == "solid":
        t = ("faces", t[1], [])
    return float(kb_.NK().distances(t, [tuple(p)])[0])


def _inside(node, p) -> bool:
    """On or in a leaf (a solid's interior counts)"""
    if node.kind == "solid":
        return kb_._kbody.classify(node.body, p) in ("inside", "boundary")
    return _dist_to(node, p) <= _TOL


# ----------------------------------------------------------------------------- curves


def _sub_edge(edge: EdgeNode, u0: float, u1: float) -> EdgeNode:
    """The part of an edge between two of its parameters (0..1 along its length)"""
    from .one_d import Edge

    if u0 <= 1e-12 and u1 >= 1 - 1e-12:
        return EdgeNode(edge.pieces)
    return Edge(EdgeNode(edge.pieces)).trim(u0, u1).wrapped


def clip_edges(edge: EdgeNode, targets: list, keep: str = "inside") -> list[EdgeNode]:
    """The parts of an edge on / in any of the target leaves (keep="outside": on / in none), as edges"""
    pieces, _ = kb_.NK().clip_curve(_pieces(edge), [_target(t) for t in targets], keep, False, False, _TOL)
    return [EdgeNode(p) for p in pieces]


def _curve_vs(edge: EdgeNode, other, touched: bool) -> list:
    """Nodes where an edge meets a leaf: its overlapping pieces as edges, single meeting points as vertices"""
    pieces, points = kb_.NK().clip_curve(_pieces(edge), [_target(other)], "inside", True, touched, _TOL)
    return [EdgeNode(p) for p in pieces] + [VertexNode(tuple(float(c) for c in p)) for p in points]


# ----------------------------------------------------------------------------- surfaces


def _plane_of(face):
    rec = kb_.face_rec(face)
    if rec.kind != "plane" or rec.normal is None:
        return None
    return Vector(kb_.face_props(face)[1]), Vector(rec.normal).normalized()


def _coplanar(a, b) -> bool:
    pa, pb = _plane_of(a), _plane_of(b)
    if pa is None or pb is None:
        return False
    (oa, na), (ob, nb) = pa, pb
    return abs(abs(na.dot(nb)) - 1) < 1e-9 and abs((ob - oa).dot(na)) < _TOL


def _faces_of(leaf) -> list[FaceNode]:
    if leaf.kind == "face":
        return [leaf]
    if leaf.kind in ("shell", "solid"):
        return kb_.body_faces(leaf.body)
    return []


def _boundary_contact(a: FaceNode, b: FaceNode) -> list:
    """Where two coplanar faces without a common area meet along their boundaries: the parts of each one's
    boundary edges lying on the other (OCCT's section of the two faces)"""
    out: list = []
    for x, y in ((a, b), (b, a)):
        for lp in kb_.face_loops(x):
            for e in lp:
                for piece in clip_edges(e, [y]):
                    if not any(_on_edge(piece, m) for m in out):
                        out.append(piece)
    return out


def _on_edge(e: EdgeNode, other: EdgeNode) -> bool:
    """An edge lying on another (its ends and middle near it: the clipped ends run up to the tolerance zone's
    width past the boundary they stop at, as the kernel's clip_curve finds them)"""
    return all(_dist_to(other, p) <= 10 * _TOL for p in _probe_points(e))


def _probe_points(e: EdgeNode) -> list:
    """An edge's ends and middle"""
    from .one_d import Edge

    c = kb_.curve(e)
    return [tuple(c.start), tuple(c.end), tuple(Edge(e).position_at(0.5))]


def _face_face(a: FaceNode, b: FaceNode, touched: bool) -> list:
    if _coplanar(a, b):
        res = kb_.faces_boolean("intersect", [a], [b])
        if res:
            return res
        edges = _boundary_contact(a, b)
        if edges:
            return edges
        return _contacts(a, b) if touched else []
    if kb_.NK().same_surface(a.body._shape, a.index, b.body._shape, b.index, _TOL):
        # faces on one curved surface: their common area (the kernel's boolean of their sheets)
        try:
            body = kb_.NK().boolean("common", kb_.face_sheet(a)._shape, [kb_.face_sheet(b)._shape]).shape
        except kb_.KernelError as e:
            if e.code != _EMPTY:
                raise kb_.refused("intersect", e) from None
            return []
        S = kb_.Sheet(body)
        return [x for x in kb_.body_faces(S) if kb_.face_props(x)[0] > 1e-12] if S._faces else []
    try:
        pieces, points = kb_.NK().face_intersections(a.body._shape, a.index, b.body._shape, b.index, touched, _TOL)
    except kb_.KernelError as e:
        if getattr(e, "code", "") == "Unsupported":
            raise kb_.unsupported("intersection of two curved faces") from None
        raise kb_.refused("intersect", e) from None
    return [EdgeNode(p) for p in pieces] + [VertexNode(tuple(float(c) for c in p)) for p in points]


def _contacts(a, b) -> list:
    """Points where two leaves only touch: vertices of one lying on the other"""
    out = []
    for x, y in ((a, b), (b, a)):
        for v in _vertices_of(x):
            if _dist_to(y, v) <= _TOL and not any(math.dist(v, n.p) <= _TOL for n in out):
                out.append(VertexNode(v))
    return out


def _vertices_of(leaf) -> list:
    if leaf.kind == "vertex":
        return [leaf.p]
    if leaf.kind in ("edge", "wire"):
        pts = []
        for e in _edges_of(leaf):
            c = kb_.curve(e)
            pts += [c.start, c.end]
        return pts
    if leaf.kind == "face":
        P = leaf.body
        return [kb_.curve(e).start for lp in kb_.face_loops(leaf) for e in lp]
    return list(leaf.body.vertices())


# ----------------------------------------------------------------------------- leaf pairs


def _pair(a, b, touched: bool) -> list:
    """Nodes where two leaves meet"""
    da, db = _DIM[a.kind], _DIM[b.kind]
    if da > db:
        a, b, da, db = b, a, db, da
    if da == 0:
        # a point on a solid's boundary is in it (BRepAlgoAPI_Common keeps it)
        return [VertexNode(a.p)] if _inside(b, a.p) else []
    if da == 1:
        out = []
        for e in _edges_of(a):
            out += _curve_vs(e, b, touched)
        return out
    if da == 2 and db == 2:
        out = []
        for fa in _faces_of(a):
            for fb in _faces_of(b):
                out += _face_face(fa, fb, touched)
        return out
    if da == 2 and db == 3:
        out = []
        boundary = kb_.body_faces(b.body)
        for f in _faces_of(a):
            # a face on the solid's boundary plane: its overlap with the boundary faces (BRepAlgoAPI_Common
            # keeps it); any other face: the kernel's boolean of its sheet with the solid
            if any(_coplanar(f, sf) for sf in boundary):
                faces = boundary_overlap(f, b)
            else:
                try:
                    body = kb_.NK().boolean("common", kb_.face_sheet(f)._shape, [b.body._shape]).shape
                    S = kb_.Sheet(body)
                    faces = [x for x in kb_.body_faces(S) if kb_.face_props(x)[0] > 1e-12] if S._faces else []
                except kb_.KernelError as e:
                    if e.code != _EMPTY:
                        raise kb_.refused("intersect", e) from None
                    faces = []
            if faces:
                out += faces
            elif touched:
                out += _boundary_touch(f, b)
        return out
    # solid & solid
    res = kb_.boolean("intersect", a, [b])
    if not res and touched:
        return touch_nodes(a, b)
    if touched:
        return list(res) + touch_nodes(a, b)
    return list(res)


def boundary_overlap(face, solid) -> list:
    """The parts of a planar face lying on a solid's planar boundary faces: a face on the boundary is in the
    solid (BRepAlgoAPI_Common keeps the overlap)"""
    out: list = []
    for sf in kb_.body_faces(solid.body):
        if _coplanar(face, sf):
            out += [x for x in kb_.faces_boolean("intersect", [face], [sf]) if kb_.face_props(x)[0] > 1e-12]
    return out


def _boundary_touch(face, solid) -> list:
    out = []
    for sf in kb_.body_faces(solid.body):
        out += [n for n in _face_face(face, sf, True)]
    return out


def touch_nodes(a, b) -> list:
    """Boundary contacts of two leaves (two solids: _solid_touch), else the points where they touch"""
    if a.kind == "solid" and b.kind == "solid":
        return _solid_touch(a, b)
    if {a.kind, b.kind} in ({"solid", "edge"}, {"solid", "wire"}):
        return _curve_boundary_touch(a, b) if a.kind == "solid" else _curve_boundary_touch(b, a)
    if a.kind in ("face", "shell") and b.kind in ("face", "shell"):
        return _surface_touch(a, b)
    return _contacts(a, b)


def _surface_touch(a, b) -> list:
    """Points where two faces / shells touch (upstream's Mixin2D.touch): corners of one on the other and the
    points where their surfaces meet without crossing, less points on what they share (the intersection's
    faces and edges) and crossings of their boundary edges that are corners of neither"""
    pts = [v.p for v in _contacts(a, b)]
    for fa in _faces_of(a):
        for fb in _faces_of(b):
            if _coplanar(fa, fb):
                continue
            try:
                _, points = kb_.NK().face_intersections(fa.body._shape, fa.index, fb.body._shape, fb.index, True, _TOL)
            except kb_.KernelError as e:
                raise kb_.refused("touch", e) from None
            pts += [tuple(float(c) for c in p) for p in points]
    shared = [n for n in _off_common_faces(_pair(a, b, False)) if n.kind in ("edge", "face")]
    rims_a = [e for f in _faces_of(a) for lp in kb_.face_loops(f) for e in lp]
    rims_b = [e for f in _faces_of(b) for lp in kb_.face_loops(f) for e in lp]
    corners = _vertices_of(a) + _vertices_of(b)
    out: list = []
    for p in pts:
        if any(math.dist(p, n.p) <= _TOL for n in out):
            continue
        on_rims = any(_dist_to(e, p) <= _TOL for e in rims_a) and any(_dist_to(e, p) <= _TOL for e in rims_b)
        if on_rims and not any(math.dist(p, c) <= _TOL for c in corners):
            continue
        if any(_dist_to(n, p) <= _TOL for n in shared):
            continue
        out.append(VertexNode(p))
    return out


def _curve_boundary_touch(solid, curve) -> list:
    """Where a curve meets a solid's boundary (upstream's Solid.touch(Edge): the curve's ends on the boundary
    and every point where it reaches a boundary face, a tangent contact or a crossing)"""
    out = [VertexNode(p) for p in _vertices_of(curve) if _dist_to(solid, p) <= _TOL]
    boundary = ("faces", solid.body._shape, [])
    for e in _edges_of(curve):
        pieces, points = kb_.NK().clip_curve(_pieces(e), [boundary], "inside", True, True, _TOL)
        out += [VertexNode(tuple(float(c) for c in p)) for p in points]
        # a tangent contact comes back as the short stretch within tolerance of the surface, centred on it
        out += [VertexNode(_probe_points(EdgeNode(p))[2]) for p in pieces]
    uniq: list = []
    for v in out:
        if not any(math.dist(v.p, u.p) <= _TOL for u in uniq):
            uniq.append(v)
    return uniq


def _on_faces(node, faces: list) -> bool:
    """A contact node lying on any of the faces: a point on one, an edge with a piece on one, a face overlapping
    one (upstream's BRepAlgoAPI_Common / distance tests)"""
    if not faces:
        return False
    if node.kind == "vertex":
        # a contact point is within _TOL of where the faces meet, and so within 2 _TOL of a face that holds it
        return any(_dist_to(f, node.p) <= 2 * _TOL for f in faces)
    if node.kind == "edge":
        from .one_d import Edge

        return any(Edge(p).length > _TOL for p in clip_edges(node, faces, "inside"))
    return any(_coplanar(node, f) and any(kb_.face_props(x)[0] > 1e-12 for x in kb_.faces_boolean("intersect", [node], [f]))
               for f in faces)


def _same_contact(n, m) -> bool:
    """Two contact nodes of one kind that are the same geometry (upstream's is_duplicate)"""
    if n.kind != m.kind:
        return False
    if n.kind == "vertex":
        return math.dist(n.p, m.p) <= _TOL
    if n.kind == "edge":
        # either way round: the two face pairs that meet along a line give it in opposite directions
        from .one_d import Edge

        ln, lm = Edge(n).length, Edge(m).length
        return abs(ln - lm) <= _TOL and abs(sum(Edge(p).length for p in clip_edges(n, [m], "inside")) - ln) <= _TOL
    (an, cn), (am, cm) = kb_.face_props(n), kb_.face_props(m)
    return abs(an - am) <= _TOL and math.dist(cn, cm) <= _TOL and _coplanar(n, m)


def _solid_touch(a, b) -> list:
    """Where two solids' boundaries meet outside their common volume (upstream Solid.touch): the faces, edges and
    points where their faces meet, pair by pair, without those on the common solids' faces, each kept only when no
    face (and, for a point, no edge) of the contact holds it"""
    held = [f for s in kb_.boolean("intersect", a, [b]) for f in kb_.body_faces(s.body)]
    raw: list = []
    for fa in kb_.body_faces(a.body):
        for fb in kb_.body_faces(b.body):
            for n in _face_face(fa, fb, True):
                if any(_same_contact(n, m) for m in raw) or _on_faces(n, held):
                    continue
                raw.append(n)
    faces = [n for n in raw if n.kind == "face"]
    edges = [n for n in raw if n.kind == "edge"]
    return [n for n in raw if n.kind == "face"
            or (n.kind == "edge" and not _on_faces(n, faces))
            or (n.kind == "vertex" and not _on_faces(n, faces) and not any(_dist_to(e, n.p) <= 2 * _TOL for e in edges))]


# ----------------------------------------------------------------------------- shapes


def _as_nodes(shape: Any) -> list:
    return _leaves(shape.wrapped)


def intersect(a: Any, b: Any, tolerance: float, include_touched: bool):
    """a ∩ b for one operand b (a Shape or geometry): a ShapeList, or None for nothing"""
    from .shape_core import Shape, ShapeList

    b = Shape.as_shape(b)
    if a.is_empty or b.is_empty:
        return None
    if b.wrapped.kind == "compound" and hasattr(b, "_global_elements"):
        return b._intersect(a, tolerance, include_touched)
    da, db = _dim(a), _dim(b)
    res: list = []
    if da == db == 3:
        res = a._bool_op_list((a,), (b,), "common")
        nodes = [s.wrapped for s in res]
        if include_touched:
            nodes += [n for la in _as_nodes(a) for lb in _as_nodes(b) for n in touch_nodes(la, lb)]
    elif da == db == 2 and all(_coplanar_all(a, b)):
        res = a._bool_op_list((a,), (b,), "common")
        nodes = [s.wrapped for s in res]
        if not nodes:
            # faces meeting only along their boundaries: the section edges there
            for fa in [f for l in _as_nodes(a) for f in _faces_of(l)]:
                for fb in [f for l in _as_nodes(b) for f in _faces_of(l)]:
                    nodes += [e for e in _boundary_contact(fa, fb) if not any(_on_edge(e, m) for m in nodes)]
        if not nodes and include_touched:
            nodes = [n for la in _as_nodes(a) for lb in _as_nodes(b) for n in _contacts(la, lb)]
    else:
        nodes = []
        for la in _as_nodes(a):
            for lb in _as_nodes(b):
                nodes += _pair(la, lb, include_touched)
        if da == db == 2:
            nodes = _off_common_faces(nodes)
    nodes = _dedupe(nodes)
    if not nodes:
        return None
    # the boolean's own results keep what it gave them (the operand's joints, label, ...)
    made = {id(s.wrapped): s for s in res}
    return ShapeList(made.get(id(n)) or Shape.cast(n) for n in nodes)


def _off_common_faces(nodes: list) -> list:
    """Surfaces meeting: their common faces and the section edges not touching those faces' boundaries (as
    upstream's Mixin2D._intersect filters BRepAlgoAPI_Section's edges by distance to the common faces' edges)"""
    from .one_d import Edge

    faces = [n for n in nodes if n.kind == "face"]
    if not faces:
        return nodes
    rims = [Edge(e) for f in faces for lp in kb_.face_loops(f) for e in lp]
    return [n for n in nodes if n.kind != "edge" or not any(Edge(n).distance_to(r) <= _TOL for r in rims)]


def _coplanar_all(a, b):
    fa = [f for l in _as_nodes(a) for f in _faces_of(l)]
    fb = [f for l in _as_nodes(b) for f in _faces_of(l)]
    if not fa or not fb:
        yield False
        return
    for x in fa:
        for y in fb:
            yield _coplanar(x, y)


def _dedupe(nodes: list) -> list:
    """Drop vertices lying on a returned edge / face, repeated points and repeated edges (two face pairs that
    meet along one line give it twice, either way round)"""
    out = []
    bigger = [n for n in nodes if n.kind != "vertex"]
    for n in nodes:
        if n.kind == "edge" and any(_same_contact(n, m) for m in out if m.kind == "edge"):
            continue
        if n.kind == "vertex":
            if any(math.dist(n.p, m.p) <= _TOL for m in out if m.kind == "vertex"):
                continue
            if any(_dist_to(m, n.p) <= _TOL for m in bigger):
                continue
        out.append(n)
    return out


def touch(a: Any, b: Any, tolerance: float):
    """Boundary contacts between two shapes"""
    from .shape_core import Shape, ShapeList

    b = Shape.as_shape(b)
    if a.is_empty or b.is_empty:
        return ShapeList()
    if _dim(a) < 2 and _dim(b) < 2:
        return ShapeList()
    nodes = []
    for la in _as_nodes(a):
        for lb in _as_nodes(b):
            if _DIM[la.kind] >= 2 or _DIM[lb.kind] >= 2:
                nodes += touch_nodes(la, lb)
    return ShapeList(Shape.cast(n) for n in _dedupe(nodes))


def section(a: Any, b: Any) -> tuple[list, list]:
    """(vertices, edges) where two shapes meet: OCCT's BRepAlgoAPI_Section, which meets boundaries (the faces
    of solids) and keeps the vertices of the section edges"""
    nodes = []
    for la in _as_nodes(a):
        for lb in _as_nodes(b):
            xs = _faces_of(la) if la.kind == "solid" else [la]
            ys = _faces_of(lb) if lb.kind == "solid" else [lb]
            for x in xs:
                for y in ys:
                    if x.kind == "face" and y.kind == "face":
                        nodes += _face_face(x, y, True) if not _coplanar(x, y) else []
                    else:
                        nodes += _pair(x, y, True)
    edges = [n for n in nodes if n.kind == "edge"]
    verts = [n for n in nodes if n.kind == "vertex"]
    for e in edges:
        c = kb_.curve(e)
        for p in ((c.start,) if c.closed else (c.start, c.end)):
            verts.append(VertexNode(p))
    uniq = []
    for v in verts:
        if not any(math.dist(v.p, u.p) <= _TOL for u in uniq):
            uniq.append(v)
    return uniq, edges


def edges_boolean(op: str, args, tools):
    """cut / common of curves: the parts of the args' edges off / on the tools"""
    tool_leaves = [l for t in tools for l in _leaves(t.wrapped)]
    keep = "inside" if op == "common" else "outside"
    out = []
    for s in args:
        out += _clipped_runs(s, tool_leaves, keep)
    if not out:
        return None
    return out[0] if len(out) == 1 else CompoundNode(out)


def _clipped_runs(shape, targets: list, keep: str) -> list:
    """The parts of a curve shape's edges kept by clip_edges; a wire's parts joined again into wires where
    they connect (OCCT's boolean keeps a wire's pieces wires)"""
    out = []
    for leaf in _leaves(shape.wrapped):
        if leaf.kind == "edge":
            out += clip_edges(leaf, targets, keep)
        elif leaf.kind == "wire":
            pieces = [p for e in leaf.edges for p in clip_edges(e, targets, keep)]
            if len(pieces) < 2:
                out += pieces
                continue
            from .one_d import Edge, Wire  # pylint: disable=import-outside-toplevel

            for w in Wire.combine([Edge(p) for p in pieces]):
                out += [w.wrapped] if len(w.edges()) > 1 else [w.edges()[0].wrapped]
    return out


def mixed_boolean(op: str, args, tools):
    """Booleans of shapes of different dimensions: the lower-dimensional side clipped by the other"""
    from .shape_core import Shape

    da = max(_dim(s) for s in args)
    dt = max(_dim(s) for s in tools)
    if op == "cut" and da > dt:
        nodes = [s.wrapped for s in args]
        return nodes[0] if len(nodes) == 1 else CompoundNode(nodes)
    low, high = (args, tools) if da < dt else (tools, args)
    dl = min(da, dt)
    high_leaves = [l for s in high for l in _leaves(s.wrapped)]
    out: list = []
    if dl == 2:
        tool = kb_.operand(CompoundNode([l for l in high_leaves if l.kind == "solid"]))
        for s in low:
            for f in [f.wrapped for f in s.faces()]:
                if tool is None:
                    if op == "cut":
                        out.append(f)
                    continue
                try:
                    body = kb_.NK().boolean("cut" if op == "cut" else "common", kb_.face_sheet(f)._shape, [tool]).shape
                except kb_.KernelError as e:
                    if e.code == _EMPTY:
                        continue
                    raise kb_.refused(op, e) from None
                S = kb_.Sheet(body)
                out += [x for x in kb_.body_faces(S) if kb_.face_props(x)[0] > 1e-12] if S._faces else []
        # a cut's faces among the tools cut the sheet too (OCCT's cut takes every tool: the parts of the
        # sheet lying on a tool face go)
        sheet_tools = [f for l in high_leaves if l.kind in ("face", "shell") for f in _faces_of(l)]
        if op == "cut" and out and sheet_tools:
            from ._booleans import _faces

            out = _faces("cut", out, sheet_tools)
    elif dl == 1:
        keep = "outside" if op == "cut" else "inside"
        for s in low:
            out += _clipped_runs(s, high_leaves, keep)
    else:
        for s in low:
            for v in [v.wrapped for v in s.vertices()]:
                inside = any(_inside(t, v.p) for t in high_leaves)
                if inside == (op == "common"):
                    out.append(v)
    if not out:
        return None
    return out[0] if len(out) == 1 else CompoundNode(out)


def line_face_hits(shape: Any, axis: Any, tol: float) -> list:
    """(face node, distance from axis.position) for each crossing of the axis's line with a face (the kernel's
    ray hits both ways along the line), nearest first"""
    o = tuple(axis.position)
    d = tuple(axis.direction)
    nd = tuple(-x for x in d)
    hits = []
    for leaf in _leaves(shape.wrapped):
        if leaf.kind in ("solid", "shell"):
            P, faces = leaf.body, None
        elif leaf.kind == "face":
            P, faces = kb_.face_sheet(leaf), leaf
        else:
            continue
        try:
            off, face, _, dist = kb_.NK_native().ray_hits(kb_.NK(), P._shape, [o, o], [d, nd])
        except kb_.KernelError as e:
            raise kb_.refused("ray", e) from None
        face, dist = list(face), list(dist)
        at_origin = {face[k] for k in range(off[1]) if dist[k] <= 1e-9}
        for k in range(off[2]):
            if k >= off[1] and dist[k] <= 1e-9 and face[k] in at_origin:
                continue  # a crossing at the axis's position, met by both rays
            node = faces if faces is not None else FaceNode(P, int(face[k]))
            hits.append((node, float(dist[k]) ** 2))
    hits.sort(key=lambda x: x[1])
    return hits

"""
build123d topology -> ICadKernel (``mechfaber_cad_kernel._native``) on the active kernel.

Everything in the build123d fork that needs real geometry comes through this module or the trait directly:
shape handles, batched columns, curve spans and the trait's operations. Nothing here computes geometry; it
packs arguments, reads results, and raises the kernel's refusal as BackendError (no retry, no second way).

Conventions: build123d's transforms are column-vector 3x4 (``build123d._gp.gp_Trsf``); this module's are
row-vector 4x4 (p' = p . A + t), converted by ``row4``; ICadKernel placements are column-vector 4x4.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import EMPTY, KernelError

from build123d._knodes import (
    EMPTY as EMPTY_NODE,  # noqa: F401
    CompoundNode,
    EdgeNode,
    FaceNode,
    Node,
    ShellNode,
    SolidNode,
    VertexNode,
    WireNode,
)

from . import _kbody

# the fork's bodies: ICadKernel handles with the record interface (topology/_kbody.py)
Part = _kbody.Part
Sheet = _kbody.Sheet
handle = _kbody.handle
body_id = _kbody.body_id


def NK() -> Any:
    """The ICadKernel instance of the active kernel (mechfaber_cad_kernel._native)."""
    return _kbody.kernel()


def NK_native() -> Any:
    return _native


def _placement(m4) -> list[list[float]]:
    """A row-vector 4x4 as ICadKernel's column-vector placement (its transpose)"""
    return [[float(m4[j][i]) for j in range(4)] for i in range(4)]


class BackendError(RuntimeError):
    """The active kernel refused or cannot do an operation build123d asked for."""


# what a refusal on the ICadKernel path raises (for narrow excepts around kernel calls)
NATIVE_ERRORS = (KernelError, BackendError, NotImplementedError)
ENGINE_ERRORS = (KernelError,)
# what cleaning (topology/_clean.py) raises when the kernel refuses part of it
CLEAN_ERRORS = NATIVE_ERRORS


def refused(op: str, e: BaseException) -> BackendError:
    code = getattr(e, "code", type(e).__name__)
    return BackendError(f"{op}: the active kernel refused ({code}): {e}")


def unsupported(what: str, hint: str = "") -> NotImplementedError:
    msg = f"{what} is not supported by the faber backend of build123d yet"
    return NotImplementedError(msg + (f"; {hint}" if hint else ""))


def _bc():
    from . import _bridge_curves  # pylint: disable=import-outside-toplevel

    return _bridge_curves


# ----------------------------------------------------------------------------- transforms

def row4(trsf) -> list[list[float]]:
    m = trsf.m
    return [[m[0][0], m[1][0], m[2][0], 0.0], [m[0][1], m[1][1], m[2][1], 0.0],
            [m[0][2], m[1][2], m[2][2], 0.0], [m[0][3], m[1][3], m[2][3], 1.0]]


def is_identity(trsf) -> bool:
    m = trsf.m
    return all(abs(m[i][j] - (1.0 if i == j else 0.0)) < 1e-15 for i in range(3) for j in range(4))


def _wrap_body(body: Any) -> Any:
    return _kbody.wrap(body)


def transform_body(P: Any, m4) -> Any:
    pl = _placement(m4)
    rigid = _is_rigid(m4)
    try:
        if rigid:
            b = P._shape.moved(pl)          # a placement: no kernel call, no geometry copy
        else:
            # a sheet of planar faces under a degenerate map is rebuilt from its mapped boundary
            b = _native.transform_faces(NK(), P._shape, pl).shape
    except KernelError as e:
        raise refused("transform", e) from None
    moved = type(P)(b)
    # a rigid move keeps the identity a FaceMap keys by (OCCT moves keep the
    # TShape): the moved body remembers the body it was moved from
    if rigid:
        moved._cache["b3d_root"] = P._cache.get("b3d_root", P)
        moved._cache["b3d_moves"] = P._cache.get("b3d_moves", ()) + (m4,)
    return moved


def _is_rigid(m4) -> bool:
    """A rotation and translation (no scale, no mirror), row-vector or column form"""
    r = [[float(m4[i][j]) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            dot = sum(r[i][k] * r[j][k] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-9:
                return False
    det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
           - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
           + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
    return det > 0


def transform_node(node: Node, trsf) -> Node:
    if node is None or is_identity(trsf):
        return node
    m4 = row4(trsf)
    return _transform(node, m4)


def _transform(node: Node, m4) -> Node:
    k = node.kind
    own = getattr(node, "transformed", None)     # curve edges / oriented wires transform themselves
    if own is not None:
        return own(m4)
    if k == "vertex":
        p = node.p
        return VertexNode(tuple(p[0] * m4[0][i] + p[1] * m4[1][i] + p[2] * m4[2][i] + m4[3][i] for i in range(3)))
    if k == "edge":
        return _bc().as_curve_node(node).transformed(m4)
    if k == "wire":
        return WireNode([_transform(e, m4) for e in node.edges])
    if k == "face":
        return FaceNode(transform_body(face_sheet(node), m4), 0)
    if k == "shell":
        return ShellNode(transform_body(node.body, m4))
    if k == "solid":
        return SolidNode(transform_body(node.body, m4))
    if k == "compound":
        return CompoundNode([_transform(c, m4) for c in node.children])
    raise TypeError(node)


# ----------------------------------------------------------------------------- reading bodies

def body_faces(P: Any) -> list[FaceNode]:
    return [FaceNode(P, i) for i in range(len(P._faces))]


def exact_pieces(P: Any) -> list:
    """Every edge's pieces, rational circles as arcs (ICadKernel edge_pieces_exact; one call per body)"""
    try:
        return P._edge_curve_data()
    except KernelError as e:
        raise refused("edge curves", e) from None


def edge_pieces(P: Any, i: int):
    return exact_pieces(P)[i]


def body_solids(P: Any) -> list[Any]:
    """The separate solids of a body (fork Parts)."""
    if isinstance(P, Sheet):
        return []
    if P._shape.counts()["solids"] <= 1:
        return [P] if P._shape.counts()["faces"] else []   # (a count: P's faces are read when asked for)
    return _kbody.solids(P)


def decoded_shape(body: Any) -> Any:
    """The build123d shape for a body read from native bytes: its solids (a Solid, or a Part of several);
    a body with no solid is a sheet, read back as a Face (one face) or a Shell."""
    from .composite import Part as B3dPart
    from .three_d import Solid
    from .two_d import Face, Shell

    if body.counts()["solids"] == 0:
        S = Sheet(body)
        if len(S._faces) == 1:
            return Face(FaceNode(S, 0))
        return Shell(ShellNode(S))
    solids = body_solids(Part(body))
    if len(solids) == 1:
        return Solid(SolidNode(solids[0]))
    return B3dPart([Solid(SolidNode(s)) for s in solids])


def face_rec(node: FaceNode):
    return node.body._faces[node.index]


def face_props(node: FaceNode) -> tuple[float, tuple[float, float, float]]:
    r = node.body._faces[node.index]
    return r.area, r.center


def _rev_pieces(P: Any) -> list:
    """Every edge's pieces run backwards (one kernel call per body, cached)"""
    hit = P._cache.get("b3d_rev_pieces")
    if hit is None:
        spans = _bc()._body_spans(P, False)
        hit = P._cache["b3d_rev_pieces"] = _native.curve_pieces(NK(), [(s[0][0], s[1], s[2], s[3]) for s in spans])
    return hit


def face_loops(node: FaceNode) -> list[list[EdgeNode]]:
    """Boundary loops (outer first) as oriented curve edges that remember their body edge (the body's spans:
    one kernel call per body and direction)."""
    P = node.body
    bc = _bc()
    loops = P._loops()[node.index]
    out = []
    fwd_spans = rev_spans = None
    made = P._cache.setdefault("c6_loop_nodes", {})   # one node per body edge and direction: its caches persist
    for lp in loops:
        edges = []
        for ei, fwd in lp:
            n = made.get((ei, fwd))
            if n is not None:
                edges.append(n)
                continue
            if fwd:
                fwd_spans = fwd_spans or bc._body_spans(P, True)
                n = bc._node_of(fwd_spans[ei], (P, ei))
                bc.set_pieces(n, edge_pieces(P, ei))
            else:
                rev_spans = rev_spans or bc._body_spans(P, False)
                n = bc._node_of(rev_spans[ei], (P, ei))
                bc.set_pieces(n, _rev_pieces(P)[ei])
            made[(ei, fwd)] = n
            edges.append(n)
        out.append(edges)
    return out


def face_wire_nodes(node: FaceNode) -> list:
    """The face's loops as wire nodes, as OCCT's explorer gives a face's wires: on a face whose outward normal
    is against its surface's (a REVERSED face) the wire is reversed. The wire still lists and runs its edges
    as the face does (an oriented wire node keeps them the other way round, as the surface runs them)"""
    from . import _bridge_faces as bf  # pylint: disable=import-outside-toplevel

    loops = face_loops(node)
    if bf.surf(node).sense:
        return [WireNode(lp) for lp in loops]
    bc = _bc()
    return [bc.OrientedWireNode([e.oriented(not e.fwd) for e in reversed(bc.as_curve_nodes(lp))], False)
            for lp in loops]


def face_loop_pieces(node: FaceNode) -> list[list]:
    """Each loop of a face (outer first) as one list of pieces in the loop's direction"""
    return [[p for e in lp for p in e.pieces] for lp in face_loops(node)]


def face_sheet(node: FaceNode) -> Any:
    """The face as a one-face sheet (cached on the node)."""
    if node._sheet is None:
        P = node.body
        if len(P._faces) == 1:
            node._sheet = P if isinstance(P, Sheet) else Sheet(handle(P))
        else:
            sheets = P._cache.setdefault("b3d_face_sheets", {})
            hit = sheets.get(node.index)
            if hit is None:
                others = [i for i in range(len(P._faces)) if i != node.index]
                try:
                    hit = sheets[node.index] = Sheet(NK().remove_faces(P._shape, others))
                except KernelError as e:
                    raise refused("face", e) from None
                from . import _bridge_faces as bf  # pylint: disable=import-outside-toplevel

                bf.carry_frames(hit, [(bf.face_frames(P).get(node.index), 0)])
            node._sheet = hit
    return node._sheet


def oriented_sheet(node: FaceNode) -> Any:
    """The face as a one-face sheet the way round build123d holds it. A face reversed with ``-face`` is
    the kernel's face with a flag on its one-face sheet (_bridge_faces attrs), which the kernel never
    sees; an operation that reads the orientation (a sewing: OCCT keeps the first face's and turns the
    others to agree) is given it turned over in the kernel (ICadKernel turn_over_sheet). Cached on the
    sheet."""
    from . import _bridge_faces as bf  # pylint: disable=import-outside-toplevel

    sheet = face_sheet(node)
    if len(sheet._faces) != 1 or not bf.get_attrs(sheet)[1]:
        return sheet
    hit = sheet._cache.get("b3d_turned_over")
    if hit is None:
        try:
            hit = Sheet(_native.turn_over_sheet(NK(), sheet._shape).shape)
        except KernelError as e:
            raise refused("turn over", e) from None
        # what the face keeps whichever way round it faces, as _flipped keeps it: the axis a surface of
        # revolution stands on and the direction of an extrusion (OCCT's surface is not changed by Reversed)
        fr, _ = bf.get_attrs(sheet)
        bf.set_attrs(hit, fr if fr is not None and fr[0] == "A" else None, False,
                     bf.extrusion_of(node, recorded_only=True))
        sheet._cache["b3d_turned_over"] = hit
    return hit


def surface_normal(node: FaceNode, point: Optional[Sequence[float]] = None) -> tuple[float, float, float]:
    """Outward normal of the face at (the surface point nearest) a point; at its centre when no point is given
    (ICadKernel face_normals_at)."""
    r = face_rec(node)
    if r.kind == "plane" and r.normal is not None:
        return tuple(r.normal)
    if point is None:
        point = face_props(node)[1]
    try:
        n = _native.face_normals_at(NK(), node.body._shape, int(node.index), [tuple(point)])
    except KernelError as e:
        raise refused("face normal", e) from None
    return tuple(n[0].tolist())


def face_plane_frame(node: FaceNode):
    """(centroid, x direction, outward normal) of a planar face."""
    _, c = face_props(node)
    n = surface_normal(node)
    # the X of the face's plane (OCCT's surface Position): the frame build123d gave the face, moved
    # with it, else the kernel's default frame for the canonical outward normal
    from . import _bridge_faces as bf  # pylint: disable=import-outside-toplevel

    d = bf.surf(node).definition
    return tuple(c), tuple(d[1][3:6]), tuple(n)


# ----------------------------------------------------------------------------- edges

class NodeCurve:
    """The reading interface of the old engine's Curve (pieces, data(), start, end, closed, length, point_at,
    tangent_at, points, reversed, transformed, normal) on an edge node: every value from the kernel."""

    __slots__ = ("_n",)

    def __init__(self, node: EdgeNode) -> None:
        self._n = _bc().as_curve_node(node)

    @property
    def node(self):
        return self._n

    @property
    def pieces(self) -> list:
        return [(k, list(v)) for k, v in self._n.pieces]

    def data(self) -> list:
        return self.pieces

    @property
    def start(self):
        return self._n.ends()[0]

    @property
    def end(self):
        return self._n.ends()[1]

    @property
    def closed(self) -> bool:
        return math.dist(*self._n.ends()) < 1e-6

    @property
    def length(self) -> float:
        return self._n.length

    def point_at(self, u: float):
        return self._n.point_at(u)

    def tangent_at(self, u: float):
        from .one_d import Edge  # pylint: disable=import-outside-toplevel

        return tuple(Edge(self._n).tangent_at(u))

    def points(self, n: int = 32) -> list:
        (row,) = _native.spans_points_at_fractions(NK(), [self._n.span], [i / n for i in range(n + 1)])
        return [p for _, p in row]

    def reversed(self) -> "NodeCurve":
        return NodeCurve(self._n.oriented(not self._n.fwd))

    def transformed(self, m4) -> "NodeCurve":
        return NodeCurve(self._n.transformed(m4))


def curve(node: EdgeNode) -> NodeCurve:
    return NodeCurve(node)


def edge_start_tangent(node: EdgeNode):
    """The point and tangent at the start of the edge's curve, whichever way the edge runs (upstream reads
    BRep_Tool.Curve at the first parameter of BRep_Tool.Range: the curve, not the oriented edge)"""
    from .one_d import Edge  # pylint: disable=import-outside-toplevel

    e = Edge(node)
    if not e.is_forward:
        e = Edge(e._node().oriented(True))
    return tuple(e.position_at(0)), tuple(e.tangent_at(0))


# ----------------------------------------------------------------------------- bounding boxes

def _curve_leaves(node: Node) -> list:
    k = node.kind
    if k == "edge":
        return [node]
    if k == "wire":
        return list(node.edges)
    if k == "compound":
        return [e for c in node.children for e in _curve_leaves(c)]
    return []


def node_bbox(node: Node, optimal: bool = True):
    if node is None:
        return None
    k = node.kind
    if k in ("solid", "shell"):
        b = node.body.bbox
        return tuple(b.min), tuple(b.max)
    if k == "face":
        b = face_sheet(node).bbox
        return tuple(b.min), tuple(b.max)
    if k == "vertex":
        return tuple(node.p), tuple(node.p)
    if k == "compound":
        boxes = [node_bbox(c, optimal) for c in node.children if c.kind not in ("edge", "wire")]
        curves = _curve_leaves(node)
        if curves:
            boxes.append(node_bbox(WireNode(curves), optimal))
        boxes = [b for b in boxes if b is not None]
        if not boxes:
            return None
        lo = tuple(min(b[0][i] for b in boxes) for i in range(3))
        hi = tuple(max(b[1][i] for b in boxes) for i in range(3))
        return lo, hi
    nodes = _bc().as_curve_nodes(_curve_leaves(node))
    if not nodes:
        return None
    todo = [n for n in nodes if n._box is None and _bc()._body_of(n) is None]
    if len(todo) > 1:
        try:
            for n, b in zip(todo, _native.span_bboxes(NK(), [n.span for n in todo])):
                n._box = tuple(b)
        except KernelError as e:
            raise refused("bounding box", e) from None
    boxes = [n.bbox() for n in nodes]
    lo = tuple(min(b[i] for b in boxes) for i in range(3))
    hi = tuple(max(b[3 + i] for b in boxes) for i in range(3))
    return lo, hi


def _obb_parts(node: Node, shapes: list, curves: list) -> None:
    k = node.kind
    if k in ("solid", "shell"):
        shapes.append(node.body._shape)
    elif k == "face":
        shapes.append(face_sheet(node)._shape)
    elif k in ("edge", "wire"):
        curves.extend(_curve_leaves(node))
    elif k == "compound":
        for c in node.children:
            _obb_parts(c, shapes, curves)


class OBB:
    """An oriented box (ICadKernel oriented_bbox): the smallest over the principal axes of the shape's points,
    the world axes and the frames of its straight edges and planar faces."""

    def __init__(self, center, axes, half):
        self.center, self.axes, self.half = center, axes, half

    @classmethod
    def of(cls, node: Node) -> "OBB":
        shapes: list = []
        curves: list = []
        _obb_parts(node, shapes, curves)
        nodes = _bc().as_curve_nodes(curves)
        try:
            r = _native.oriented_bbox(NK(), shapes, [n.span for n in nodes])
        except KernelError as e:
            raise refused("oriented bounding box", e) from None
        if r is None:
            return cls(None, None, None)
        c, axes, half = r
        return cls(tuple(c), [tuple(a) for a in axes], tuple(half))

    def IsVoid(self):
        return self.center is None

    def SquareExtent(self):
        return sum((2 * h) ** 2 for h in self.half) if self.half else 0.0

    def XHSize(self):
        return self.half[0]

    def YHSize(self):
        return self.half[1]

    def ZHSize(self):
        return self.half[2]

    def _d(self, i):
        from build123d._gp import gp_XYZ

        return gp_XYZ(*self.axes[i])

    def XDirection(self):
        return self._d(0)

    def YDirection(self):
        return self._d(1)

    def ZDirection(self):
        return self._d(2)

    def Center(self):
        from build123d._gp import gp_XYZ

        return gp_XYZ(*self.center)

    def _local(self, p):
        d = [p[i] - self.center[i] for i in range(3)]
        return [sum(d[j] * self.axes[i][j] for j in range(3)) for i in range(3)]

    def IsOut(self, p):
        q = self._local(p.tup())
        return any(abs(q[i]) > self.half[i] + 1e-9 for i in range(3))

    def _corners(self):
        out = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    s = (sx * self.half[0], sy * self.half[1], sz * self.half[2])
                    out.append(tuple(self.center[i] + sum(s[k] * self.axes[k][i] for k in range(3)) for i in range(3)))
        return out

    def IsCompletelyInside(self, other):
        """Is other completely inside this box (OCCT Bnd_OBB::IsCompletelyInside)"""
        return all(not self._out_pt(c) for c in other._corners())

    def _out_pt(self, p):
        q = self._local(p)
        return any(abs(q[i]) > self.half[i] + 1e-9 for i in range(3))


# ----------------------------------------------------------------------------- building

def make_face(outer: Sequence[EdgeNode], inners: Sequence[Sequence[EdgeNode]] = (),
              normal: Optional[Sequence[float]] = None) -> FaceNode:
    """A planar face bounded by closed edge loops (outer first), each loop's edges chained end to end. With a
    normal, the face faces it (ICadKernel planar_face_toward)."""
    bc = _bc()
    loops = [bc.as_curve_nodes(list(outer))] + [bc.as_curve_nodes(list(lp)) for lp in inners]
    try:
        r = _native.planar_face_toward(NK(), [[n.span for n in lp] for lp in loops],
                                       None if normal is None else tuple(float(x) for x in normal))
    except KernelError as e:
        raise refused("make_face", e) from None
    return FaceNode(Sheet(r.shape), 0)


def prism(face: FaceNode, direction: Sequence[float], dist: float, taper_deg: float = 0.0) -> Any:
    """A solid (fork Part): the face extruded dist along unit direction (ICadKernel extrude_face; a taper
    leans the outer loop inward and the holes outward, as a draft does)."""
    t = math.radians(taper_deg)
    try:
        res = _native.extrude_face(NK(), face.body._shape, face.index, tuple(float(x) for x in direction), float(dist), t, -t)
    except KernelError as e:
        raise refused("extrude", e) from None
    return Part(res.shape)


def operand(node: Node) -> Any:
    """The kernel body for a boolean operand (several solids are joined first)."""
    bodies = solids_of(node)
    if not bodies:
        return None
    if len(bodies) == 1:
        return bodies[0]._shape
    try:
        return NK().boolean("fuse", bodies[0]._shape, [b._shape for b in bodies[1:]]).shape
    except KernelError as e:
        raise refused("fuse", e) from None


def solids_of(node: Node) -> list[Any]:
    """Fork Parts of every solid under a node."""
    if node is None:
        return []
    k = node.kind
    if k == "solid":
        return [node.body]
    if k == "compound":
        return [b for c in node.children for b in solids_of(c)]
    return []


_NOPS = {"fuse": "fuse", "cut": "cut", "intersect": "common"}


def boolean(op: str, a: Node, tools: Sequence[Node], merge: bool = True) -> list[SolidNode]:
    """A 3D boolean of a's solids with the tools' solids: the result's solids, through ICadKernel (many tools in
    one call, checked: an unsound result is refused, never retried), with its lineage kept on the result body
    (``_cache["b3d_lineage"]``: the OpResult and the operand bodies, target first). "No material left" is an
    empty result; any other refusal raises. Not ``merge``
    (build123d's clean=False, SkipClean): faces on one surface are left unmerged (ICadKernel boolean_unmerged)."""
    tleaves = _solid_leaves(a)
    pleaves = [n for t in tools for n in _solid_leaves(t)]
    targets = [n.body for n in tleaves]
    tparts = [n.body for n in pleaves]
    locs = [getattr(n, "loc", None) for n in tleaves + pleaves]
    if not targets:
        if op != "fuse" or not tparts:
            return []
        targets, tparts = tparts[:1], tparts[1:]
        if not tparts:
            return [SolidNode(p) for p in body_solids(targets[0])]
    k = NK()
    first = None
    try:
        if len(targets) > 1 and op != "fuse":
            first = (_native.boolean_checked if merge else _native.boolean_unmerged)(
                k, "fuse", targets[0]._shape, [t._shape for t in targets[1:]])
            tgt = first.shape
        else:
            tgt = targets[0]._shape
            if op == "fuse":
                targets, tparts = targets[:1], targets[1:] + tparts
        if not tparts:
            P = Part(tgt)
            return [SolidNode(p) for p in body_solids(P)]
        call = _native.boolean_checked if merge else _native.boolean_unmerged
        r = call(k, _NOPS[op], tgt, [t._shape for t in tparts])
        s = r.shape
    except KernelError as e:
        if e.code == EMPTY:
            return []
        raise refused(op, e) from None
    P = Part(s)
    # targets fused first: that fuse's lineage, then this one's (operands: the targets, then the tools)
    P._cache["b3d_lineage"] = (r if first is None else first.then(r), targets + tparts)
    P._cache["b3d_operand_locs"] = locs   # the operands' Locations, which what the boolean keeps carries
    return [SolidNode(p) for p in body_solids(P)]


def _solid_leaves(node: Node) -> list[Node]:
    """The solid nodes under a node (solids_of's, with their Locations)"""
    if node is None:
        return []
    if node.kind == "solid":
        return [node]
    if node.kind == "compound":
        return [n for c in node.children for n in _solid_leaves(c)]
    return []


def faces_boolean(op: str, a: Sequence[FaceNode], b: Sequence[FaceNode]) -> list[FaceNode]:
    """2D booleans of coplanar planar faces (ICadKernel planar_boolean: exact, on thin slabs): one face node per
    result face."""
    a, b = list(a), list(b)
    if not a + b:
        return []
    try:
        res = _native.planar_boolean(NK(), _NOPS[op], [face_sheet(f)._shape for f in a],
                                     [face_sheet(f)._shape for f in b])
    except KernelError as e:
        if e.code == "Unsupported":
            raise unsupported(f"boolean of faces: {e}") from None
        raise refused(op, e) from None
    return [FaceNode(Sheet(r.shape), 0) for r in res]


def tangent_chain(P: Any, edges: Sequence[int], firsts: Optional[Sequence[int]] = None) -> tuple[list, list]:
    """The edges grown into their tangent chains as OCCT's blend builders grow them, and each one's first face
    (ICadKernel tangent_chain)."""
    try:
        return _native.tangent_chain(NK(), P._shape, [int(i) for i in edges],
                                     None if firsts is None else [int(f) for f in firsts])
    except KernelError as e:
        raise refused("tangent chain", e) from None


def fillet(P: Any, edges: Sequence[int], r: float) -> Any:
    idx = tangent_chain(P, edges)[0]
    try:
        res = NK().fillet(P._shape, [int(i) for i in idx], float(r))
    except KernelError as e:
        raise refused("fillet", e) from None
    out = Part(res.shape)
    out._cache["b3d_lineage"] = (res, [P])
    return out


def chamfer(P: Any, edges: Sequence[int], d1: float, d2: Optional[float], faces: Optional[Sequence[int]]) -> Any:
    idx, firsts = tangent_chain(P, edges, faces)
    try:
        if d2 is None or d2 == d1:
            res = NK().chamfer(P._shape, [int(i) for i in idx], float(d1))
        else:
            res = _native.chamfer_sided(NK(), P._shape, [int(i) for i in idx], [int(f) for f in firsts],
                                        float(d1), float(d2))
    except KernelError as e:
        raise refused("chamfer", e) from None
    out = Part(res.shape)
    out._cache["b3d_lineage"] = (res, [P])
    return out


def edge_index_in(P: Any, e: EdgeNode) -> Optional[int]:
    """The index of an edge in body P: by provenance when it came from P, else the body edge of the same
    length whose middle (by arc length) is at the edge's middle (the kernel's values, compared)."""
    if e.src is not None and e.src[0] is P:
        return e.src[1]
    bc = _bc()
    node = bc.as_curve_node(e)
    ln = node.length
    tol = 1e-5 * max(1.0, ln)
    cand = [r.index for r in P._edges if abs(r.length - ln) <= tol]
    if not cand:
        return None
    mid = node.point_at(0.5)
    spans = bc._body_spans(P, True)
    rows = _native.spans_points_at_fractions(NK(), [(spans[i][0][0], spans[i][1], spans[i][2], spans[i][3]) for i in cand],
                                             [0.5])
    best, bi = None, None
    for i, row in zip(cand, rows):
        d = math.dist(row[0][1], mid)
        if d < tol and (best is None or d < best):
            best, bi = d, i
    return bi


def face_index_in(P: Any, f: FaceNode) -> Optional[int]:
    if f.body is P:
        return f.index
    a, c = face_props(f)
    for r in P._faces:
        if abs(r.area - a) <= 1e-6 * max(1.0, a) and math.dist(r.center, c) <= 1e-6 * max(1.0, math.sqrt(a)):
            return r.index
    return None


def mesh(node: Node, tolerance: float):
    """(positions, triangles) of every face/solid under a node."""
    pos: list = []
    tris: list = []
    for b in _bodies_for_mesh(node):
        try:
            m = _kbody.mesh(b, tolerance)
        except KernelError as e:
            raise refused("tessellate", e) from None
        off = len(pos)
        pos.extend(tuple(p) for p in m.positions)
        tris.extend((a + off, b_ + off, c + off) for a, b_, c in m.triangles)
    return pos, tris


def _bodies_for_mesh(node: Node) -> list:
    k = node.kind
    if k in ("solid", "shell"):
        return [node.body]
    if k == "face":
        return [face_sheet(node)]
    if k == "compound":
        return [b for c in node.children for b in _bodies_for_mesh(c)]
    return []


class _Missing:
    """An upstream helper not ported to the faber backend: importable, refused when used"""

    def __init__(self, path: str):
        self._path = path

    def __call__(self, *args, **kwargs):
        raise unsupported(self._path)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise unsupported(f"{self._path}.{name}")

    def __repr__(self):
        return f"<not ported: {self._path}>"


def missing(path: str) -> _Missing:
    return _Missing(path)

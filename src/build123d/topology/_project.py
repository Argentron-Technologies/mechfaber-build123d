"""
Projection of wires onto shapes along a direction or from a centre, for the faber backend of build123d
(upstream: OCCT's BRepProj_Projection).

Along a direction the projection is the kernel's exact curve projection (ICadKernel ``project_curves``);
from a centre it is the kernel's conical projection (``project_curves_from``: the cone from the centre
through each edge met with the face). Face by face and source edge by source edge, each projected edge
running as its source does; a refusal raises.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from build123d.geometry import TOLERANCE, Vector

from build123d._knodes import EdgeNode

from . import _bridge as kb_
from . import _kgeom as kg
from .shape_core import ShapeList, _leaves


def _sheets(target) -> list:
    """(body, face index) of every face of the target"""
    out = []
    for leaf in _leaves(target.wrapped):
        if leaf.kind == "face":
            sheet = kb_.face_sheet(leaf)
        elif leaf.kind in ("shell", "solid"):
            sheet = leaf.body
        else:
            continue
        out += [(sheet, i) for i in range(len(sheet._faces))]
    return out


def project_wire(wire, target, direction: Vector | None, center: Vector | None) -> ShapeList:
    from .one_d import Edge, Wire

    if direction is not None:
        d = Vector(direction).normalized()
    edges = []
    for src in wire.edges():
        pieces = [(k, list(v)) for k, v in src.wrapped.pieces]
        a, b = src @ 0, src @ 1
        for sheet, i in _sheets(target):
            try:
                if direction is not None:
                    curves = kg.project(sheet._shape, i, pieces, tuple(d))
                else:
                    curves = kb_.NK_native().project_curves_from(kb_.NK(), sheet._shape, i, pieces,
                                                                 tuple(Vector(center)))
            except kb_.KernelError as e:
                if e.code == "Empty":
                    continue  # the edge's projection misses this face (an answer, not a refusal)
                raise kb_.refused("project", e) from None
            for c in curves:
                e = Edge(EdgeNode([(k, list(v)) for k, v in c]))
                if e.length <= TOLERANCE:
                    continue
                if direction is not None:
                    s0, s1 = e @ 0, e @ 1

                    def off_line(p, q):
                        # distance of p from the projection line through q
                        v = Vector(p) - Vector(q)
                        return (v - d * v.dot(d)).length

                    if min(off_line(s1, a), off_line(s0, b)) < min(off_line(s0, a), off_line(s1, b)) - 1e-9:
                        e = e.reversed()
                edges.append(e)
    if not edges:
        return ShapeList()
    wires = list(Wire.combine(edges, 1e-6))
    # nearest the wire first, along the direction (or out from the centre)
    if direction is not None:
        return ShapeList(sorted(wires, key=lambda w: w.center().dot(d)))
    return ShapeList(sorted(wires, key=lambda w: (w.center() - Vector(center)).length))

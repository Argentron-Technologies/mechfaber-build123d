"""
Minimal distance between shapes on the faber backend (upstream: BRepExtrema_DistShapeShape).

Every pair is measured by the kernel: bodies (solids, shells, faces) by ICadKernel ``closest_points``,
curves against curves by ``curve_distance`` and a point against curves by ``curve_nearest``.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math
from typing import Any

from build123d._knodes import leaves as _leaves
from build123d.geometry import Vector

from . import _bridge as kb_
from . import _curves1d as c1


def _target(node):
    """The kernel's measuring target for a leaf: a solid's material, a shell's or face's trimmed faces, a
    point, or curves"""
    k = node.kind
    if k == "solid":
        return ("solid", node.body._shape)
    if k == "shell":
        return ("faces", node.body._shape)
    if k == "face":
        return ("faces", kb_.face_sheet(node)._shape)
    if k == "vertex":
        return ("point", tuple(node.p))
    edges = [node] if k == "edge" else list(node.edges)
    return ("curves", [[(pk, list(v)) for pk, v in e.pieces] for e in edges])


def _curve_nodes(leaf) -> list:
    """The curve nodes (kernel spans) of an edge or wire leaf, in order"""
    from .one_d import Edge, Wire

    return (Edge(leaf) if leaf.kind == "edge" else Wire(leaf))._nodes()


def _leaf_pair(a, b):
    """(distance, point on a, point on b) for two leaves, measured by the kernel"""
    if a.kind in ("solid", "shell", "face") or b.kind in ("solid", "shell", "face"):
        try:
            d, pa, pb = kb_.NK_native().closest_points(kb_.NK(), _target(a), _target(b))
        except kb_.KernelError as e:
            raise kb_.refused("distance", e) from None
        return d, tuple(pa), tuple(pb)
    if a.kind == "vertex" and b.kind == "vertex":
        return math.dist(a.p, b.p), tuple(a.p), tuple(b.p)
    if a.kind == "vertex" or b.kind == "vertex":
        point, curve = (a, b) if a.kind == "vertex" else (b, a)
        nodes = _curve_nodes(curve)
        (i, u, d), = c1.call("curve_nearest", [n.span for n in nodes], [tuple(point.p)])
        on = tuple(nodes[i].crv.d0(u))
        return (d, tuple(point.p), on) if a is point else (d, on, tuple(point.p))
    d, p, q = c1.call("curve_distance", [n.span for n in _curve_nodes(a)], [n.span for n in _curve_nodes(b)])
    return d, tuple(p), tuple(q)


def closest(a: Any, b: Any, points: bool = True) -> tuple[float, Any, Any]:
    """Minimal distance between two non-empty shapes and the points on each (points=False: the points may be
    None when the kernel gives the distance only)"""
    best = None
    for la in _leaves(a.wrapped):
        for lb in _leaves(b.wrapped):
            r = _leaf_pair(la, lb)
            if best is None or r[0] < best[0]:
                best = r
    if best is None:
        raise ValueError("Cannot calculate distance to or from an empty shape")
    if best[1] is None:
        if points:
            raise kb_.BackendError("closest points: the active kernel gave the distance but no closest points")
        return best[0], None, None
    return best[0], Vector(best[1]), Vector(best[2])

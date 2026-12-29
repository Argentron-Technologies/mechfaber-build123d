"""
Convexity of a Vertex, Edge or Face relative to the shape it was selected from (upstream 0.14.0's
``convexity`` properties of Vertex / Edge / Face), classified by the kernel (ICadKernel ``convexity``).

* Face: how the surface curves against its outward normal: SMOOTH (plane), CONVEX (curving away from the
  material: a boss, a sphere's outside), CONCAVE (into it: a hole), SADDLE (both).
* Edge: the crease between its two faces, sampled along it; a seam is SMOOTH.
* Vertex: selected through a face, the turn of that face's boundary at the corner; selected off a solid or
  shell, the creases of the edges meeting there.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from typing import Any

from build123d._knodes import FaceNode
from build123d.build_enums import Convexity

from . import _bridge as kb_
from . import _topods

_KINDS = (Convexity.SMOOTH, Convexity.CONVEX, Convexity.CONCAVE, Convexity.SADDLE)


def _combine(kinds: set) -> Convexity:
    turning = kinds - {Convexity.SMOOTH}
    if not turning:
        return Convexity.SMOOTH
    if len(turning) == 1:
        return turning.pop()
    return Convexity.SADDLE


def _ask(shape: Any, query: tuple) -> Convexity:
    """The kernel's convexity of a face, edge or corner; its refusal a ValueError in its own words"""
    try:
        return _KINDS[kb_.NK_native().convexity(kb_.NK(), shape, query)]
    except kb_.KernelError as e:
        raise ValueError(e.message.split(": ", 1)[-1]) from None


# ----------------------------------------------------------------------------- faces


def face_convexity(face: Any) -> Convexity:
    if face.is_empty:
        raise ValueError("an empty face has no convexity")
    node = face.wrapped
    return _ask(node.body._shape, ("face", int(node.index)))


# ----------------------------------------------------------------------------- edges


def _parent_edge(edge: Any):
    """(body, edge index, the parent leaf it is in) of an edge selected from a shape"""
    from .shape_core import find_same_topods, _topods_entities

    parent = edge.topo_parent
    if parent is None or parent.is_empty:
        raise ValueError(
            "edge has no valid parent: it was not selected from a shape, so there are no faces to "
            "classify it against - take it from a face or solid"
        )
    own = find_same_topods(edge.wrapped, _topods_entities(parent.wrapped, "edge"))
    if own is None or own.src is None:
        raise ValueError("this edge is not part of its topo_parent")
    return own


def edge_faces(edge: Any) -> list:
    """The parent's faces at the edge, as FaceNodes of its body"""
    own = _parent_edge(edge)
    P, ei = own.src
    rec = P._edges[ei]
    faces = []
    for f in rec.faces:
        if f not in faces:
            faces.append(f)
    return [FaceNode(P, f) for f in faces], own


def _is_seam(P, ei: int, f: int) -> bool:
    return sum(1 for lp in P._loops()[f] for e, _ in lp if e == ei) > 1


def edge_convexity(edge: Any) -> Convexity:
    faces, own = edge_faces(edge)
    P, ei = own.src
    if len(faces) == 1:
        if _is_seam(P, ei, faces[0].index):
            return Convexity.SMOOTH
        raise ValueError(
            "this edge lies on one face only, so there is no crease to "
            "classify - convexity needs an edge shared by two faces"
        )
    if len(faces) != 2:
        raise ValueError(f"{len(faces)} faces meet at this edge - convexity needs exactly two")
    return _ask(P._shape, ("edge", int(ei), int(faces[0].index), int(faces[1].index)))


# ----------------------------------------------------------------------------- vertices


def vertex_convexity(vertex: Any) -> Convexity:
    from .shape_core import _topods_entities

    face = None
    for step in reversed(vertex.topo_path):
        if not step.is_empty and step.wrapped.kind == "face":
            face = step.wrapped
            break
    if face is None:
        parent = vertex.topo_parent
        if parent is not None and not parent.is_empty and not parent.solids() and not parent.shells():
            holding = [f for f in _topods_entities(parent.wrapped, "face")
                       if any(_topods.is_same(v, vertex.wrapped) for v in _topods_entities(f, "vertex"))]
            if len(holding) > 1:
                raise ValueError(
                    f"this vertex is a corner of {len(holding)} faces of the "
                    f"{type(parent).__name__} it was selected from, and classifies "
                    "differently in each - select it through the face meant"
                )
            face = holding[0] if holding else None
    if face is not None:
        return _ask(face.body._shape, ("corner", int(face.index), tuple(vertex.wrapped.p)))
    return _crease_convexity(vertex)


def _crease_convexity(vertex: Any) -> Convexity:
    from .shape_core import Shape, find_same_topods, map_ancestors

    parent = vertex.topo_parent
    if parent is None or parent.is_empty:
        raise ValueError(
            "this vertex was not selected from a shape, so there is nothing "
            "to classify it against - take it from a face or solid"
        )
    amap = map_ancestors(parent.wrapped, "vertex", "edge")
    own = find_same_topods(vertex.wrapped, [v for v, _ in amap.values()])
    if own is None:
        raise ValueError("this vertex is not part of its topo_parent")
    kinds: set = set()
    for e in amap[_topods.identity_key(own)][1]:
        edge = Shape.cast(e)
        edge.topo_path = vertex.topo_path
        kinds.add(edge.convexity)
    return _combine(kinds)

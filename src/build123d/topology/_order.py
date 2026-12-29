"""
Sub-shape order of primitive solids as OCCT gives it.

``faces()`` / ``edges()`` / ``vertices()`` of a body come in a topological traversal of its faces (OCCT's
explorer order, see shape_core._topods_entities), but the face order itself, each loop's start and each
edge's direction are the kernel's. Code that indexes an unsorted list (``box.edges()[0]``,
``cylinder.faces()[0]``) or relies on tie order in ``sort_by`` / ``group_by`` picks what OCCT's primitive
builders put there, so for the primitives - box, cylinder, cone, sphere, torus - the order and the
directions of the edges are presented as OCCT's BRepPrim makes them. The kernel recognises the primitive
from the body's topology in the solid's own frame (ICadKernel ``primitive_order``); anything else keeps
the traversal order.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from typing import Any, Optional

from build123d._knodes import FaceNode

from . import _bridge as kb_


class Presentation:
    """faces: body face indices in order; edges: (body edge index, forward) in order; vertices: points"""

    __slots__ = ("faces", "edges", "vertices")

    def __init__(self, faces, edges, vertices):
        self.faces, self.edges, self.vertices = faces, edges, vertices


def presentation(P: Any, loc) -> Optional[Presentation]:
    """The OCCT order of a primitive body (None for any other body)"""
    key = ("b3d_present", None if loc is None else tuple(v for r in loc.m for v in r))
    cache = P._cache
    if key in cache:
        return cache[key]
    frame = None if loc is None else [[float(v) for v in r] for r in list(loc.m)[:3]] + [[0.0, 0.0, 0.0, 1.0]]
    # a body moved rigidly (transform_body: a new placement of the same solid, as OCCT keeps the TShape) is
    # still the primitive in its own frame: the frame is all the moves made since it was built (row-vector
    # matrices; a location given by moved/located is the last of them)
    moves = P._cache.get("b3d_moves", ())
    if moves:
        acc = [[float(i == j) for j in range(4)] for i in range(4)]
        for m4 in moves:   # column form of each move is its transpose; later moves apply last
            col = [[float(m4[j][i]) for j in range(4)] for i in range(4)]
            acc = [[sum(col[i][k] * acc[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        frame = acc
    if frame is not None:
        frame = [v for r in frame for v in r]
    try:
        got = kb_.NK_native().primitive_order(kb_.NK(), P._shape, frame)
    except kb_.KernelError as e:
        raise kb_.refused("primitive order", e) from None
    res = None if got is None else Presentation(list(got[0]), [(e, f) for e, f in got[1]],
                                                [tuple(p) for p in got[2]])
    if res is None:
        faces = face_order(P)
        if faces is not None:
            res = _traversal(P, faces)
    cache[key] = res
    return res


# ----------------------------------------------------------------------------- the face order of sewn sheets
#
# OCCT's sewing keeps its faces in the order they were given (BRepBuilderAPI_Sewing), so a sheet sewn from a
# list of faces lists them in that order; the kernel numbers a body's faces in its own canonical walk. The
# order the faces were sewn in is recorded per body (by its handle, checked by the faces' places) and the
# body's faces, then edges and vertices through them, are presented in it.

_FACE_ORDER: dict = {}
_FACE_ORDER_MAX = 50000


def _fingerprint(P: Any) -> tuple:
    return tuple((round(f.area, 9), tuple(round(c, 7) for c in f.center)) for f in P._faces)


def face_order(P: Any) -> Optional[list]:
    """The order a sewn body's faces were given in (body face indices), if one was recorded"""
    e = _FACE_ORDER.get(kb_.body_id(P))
    if e is None:
        return None
    if e[0] != _fingerprint(P):
        _FACE_ORDER.pop(kb_.body_id(P), None)
        return None
    return e[1]


def presented_faces(P: Any) -> list:
    """The body's face indices in the order faces() lists them"""
    pres = presentation(P, None)
    return list(pres.faces) if pres is not None else list(range(len(P._faces)))


def keep_order(P: Any, sources: list, lineage: dict) -> None:
    """Record the order of ``P``'s faces from the operands they continue (an operation that keeps its operands'
    faces, as sewing or taking faces out do): operand by operand, each in the order it lists its faces; faces
    no operand face became last, in the body's order"""
    rank: dict = {}
    for operand, src in enumerate(sources):
        for pos, i in enumerate(presented_faces(src)):
            rank[(operand, i)] = (operand, pos)
    place: dict = {}
    for (operand, kind, index), out in lineage["modified"]:
        if kind != "face" or (operand, index) not in rank:
            continue
        for j in out:
            r = rank[(operand, index)]
            if j not in place or r < place[j]:
                place[j] = r
    n = len(P._faces)
    order = sorted(range(n), key=lambda j: (0, place[j]) if j in place else (1, (j, 0)))
    if order == list(range(n)):
        _FACE_ORDER.pop(kb_.body_id(P), None)
        return
    if len(_FACE_ORDER) >= _FACE_ORDER_MAX:
        _FACE_ORDER.pop(next(iter(_FACE_ORDER)))
    _FACE_ORDER[kb_.body_id(P)] = (_fingerprint(P), order)
    for key in [k for k in P._cache if isinstance(k, tuple) and k and k[0] == "b3d_present"]:
        P._cache.pop(key, None)


def _traversal(P: Any, faces: list) -> Presentation:
    """faces, edges and vertices of a body met traversing its faces in the given order"""
    from .shape_core import _body_vertex_points, _snapped  # pylint: disable=import-outside-toplevel

    from .shape_core import _face_sense  # pylint: disable=import-outside-toplevel

    # each edge at the place the traversal first meets it, the way it last meets it (upstream's
    # _topods_entities keeps the first place and the last orientation; a REVERSED face meets its edges the
    # other way round)
    order: list = []
    last: dict = {}
    loops = P._loops()
    for f in faces:
        rev = not _face_sense(FaceNode(P, f))
        for lp in loops[f]:
            for ei, fwd in lp:
                if ei not in last:
                    order.append(ei)
                last[ei] = fwd != rev
    for rec in P._edges:
        if rec.index not in last:
            last[rec.index] = True
            order.append(rec.index)
    edges = [(ei, last[ei]) for ei in order]
    return Presentation(list(faces), edges, _snapped(P, _body_vertex_points(P, faces)))

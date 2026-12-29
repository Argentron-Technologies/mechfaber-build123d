"""
Splitting shapes by planes, faces and shells on the faber backend (upstream: BRepAlgoAPI_Splitter).

Returns the pieces sorted to the tool's two sides (top: the side its normal points to). Every split is the
kernel's and comes back sorted by side: solids by a plane (ICadKernel ``split_plane``) or by a sheet
(``split_solid_by_sheet``); faces and shells by a plane (``split_sheet_plane``) or by a sheet
(``split_sheet_by``); edges and wires at the points where they cross the tool (``curve_split_params``). A
shell's or wire's pieces on one side are joined again where they connect (``sew_regions``).

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from typing import Any, Sequence

from build123d._knodes import EdgeNode, FaceNode, ShellNode, SolidNode
from build123d._knodes import leaves as _leaves
from build123d.geometry import BoundBox, Plane, Vector

from . import _bridge as kb_
from . import _kgeom as kg


def _nk():
    return kb_.NK_native(), kb_.NK()


def _tool_sheet(tool):
    """The tool's faces as one kernel sheet (several leaves sewn)"""
    leaves = _leaves(tool.wrapped)
    sheets = [kb_.face_sheet(l)._shape if l.kind == "face" else l.body._shape
              for l in leaves if l.kind in ("face", "shell", "solid")]
    if len(sheets) == 1:
        return sheets[0]
    return kg.sew(sheets, 1e-6)[0]


def _solids(shape) -> list:
    return [SolidNode(p) for p in kb_.body_solids(kb_.Part(shape))]


# ----------------------------------------------------------------------------- solids


def _split_solid_by_plane(leaf, plane: Plane, size: float):
    """(top, bottom) solids of a solid cut by a plane (the kernel's split, behind and in front of it)"""
    P = leaf.body
    lo, hi = kb_.node_bbox(leaf)
    ext = size + (Vector(*[(lo[i] + hi[i]) / 2 for i in range(3)]) - plane.origin).length
    try:
        res = kg.split(P, tuple(plane.origin), tuple(plane.x_dir), tuple(plane.y_dir), ext)
    except kb_.KernelError as e:
        raise kb_.refused("split", e) from None
    if res is not None:
        behind, front = res
        tops = [SolidNode(p) for p in kb_.body_solids(kb_.Part(front))]
        bottoms = [SolidNode(p) for p in kb_.body_solids(kb_.Part(behind))]
        _share_cut(tops, bottoms)
        return tops, bottoms
    # the plane misses the solid (the kernel's answer): it lies whole on one side
    side = _tool_sides(plane, [_solid_point(leaf)])[0]
    return ([leaf], []) if side >= 0 else ([], [leaf])


def _share_cut(tops: list, bottoms: list) -> None:
    """The cut face of the pieces either side is one face (OCCT's splitter shares it between the two
    halves, facing either way), and so are its edges: the bottom pieces' copies take the top pieces' record
    keys (topology/_topods.py)"""
    from . import _topods

    def close(a, b, tol=1e-9):
        return all(abs(x - y) <= tol * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))

    for t in tops:
        P = t.body
        pf, pe = P._topo()
        pv = P._cache["verts"]
        for b in bottoms:
            Q = b.body
            qf, qe = Q._topo()
            qv = Q._cache["verts"]
            for j, g in enumerate(qf):
                for i, f in enumerate(pf):
                    if g.kind == f.kind == "plane" and close((g.area,), (f.area,)) and close(g.center, f.center):
                        _topods.share(Q, "face", j, _topods.face_key(P, i))
                        for ej in dict.fromkeys(g.edges):
                            for ei in dict.fromkeys(f.edges):
                                if _topods._same_edge(qe[ej], qv, pe[ei], pv):
                                    _topods.share(Q, "edge", ej, _topods.edge_key(P, ei))
                        break


def _solid_point(leaf):
    """A point inside a solid (on the material of its first face, just inside)"""
    from .two_d import Face

    f = kb_.body_faces(leaf.body)[0]
    q = Face(f)._interior_point_raw()
    return tuple(q - Vector(kb_.surface_normal(f, tuple(q))) * 1e-4)


def _split_solid_by_sheet(leaf, tool):
    """(top, bottom) solids of a solid cut by a sheet (the kernel's split, in front of and behind the sheet's
    normal; a sheet that does not divide it leaves it whole on its side)"""
    k, K = _nk()
    try:
        back, front = k.split_solid_by_sheet(K, leaf.body._shape, _tool_sheet(tool))
    except kb_.KernelError as e:
        raise kb_.refused("split", e) from None
    return ([n for r in front for n in _solids(r.shape)], [n for r in back for n in _solids(r.shape)])


# ----------------------------------------------------------------------------- sides


def _tool_sides(tool, points) -> list[float]:
    """Signed distances of points from a tool: + on the side its normal points to (the kernel's)"""
    if isinstance(tool, Plane):
        return [(Vector(p) - tool.origin).dot(tool.z_dir) for p in points]
    # each leaf as it is (its faces keep their own orientation; a sew could turn them), the nearest leaf's sign
    pts = [tuple(p) for p in points]
    k, K = _nk()
    per_leaf = [k.signed_distances(K, kb_.face_sheet(l)._shape if l.kind == "face" else l.body._shape, pts)
                for l in _leaves(tool.wrapped) if l.kind in ("face", "shell", "solid")]
    return [min(ds, key=abs) for ds in zip(*per_leaf)]


def _face_point(f):
    """A point on a face's material (the kernel's face_interior_point)"""
    from .two_d import Face

    return tuple(Face(f)._interior_point_raw())


# ----------------------------------------------------------------------------- faces


def _split_face(face, tool, size: float):
    """(top, bottom) pieces of a face cut by a plane (split_sheet_plane) or a sheet (split_sheet_by)"""
    k, K = _nk()
    try:
        if isinstance(tool, Plane):
            res = k.split_sheet_plane(K, kb_.face_sheet(face)._shape, tuple(tool.origin), tuple(tool.z_dir),
                                      float(size))
        else:
            res = k.split_sheet_by(K, kb_.face_sheet(face)._shape, _tool_sheet(tool))
    except kb_.KernelError as e:
        raise kb_.refused("split", e) from None
    sides: tuple[list, list] = ([], [])
    for r, ss in res:
        S = kb_.Sheet(r.shape)
        for i, s in enumerate(ss):
            if S._faces[i].area > 1e-12:
                sides[0 if s > 0 else 1].append(FaceNode(S, i))
    return sides


def _join_faces(faces: list) -> list:
    """A shell's pieces: faces joined into shells where they share edges (the kernel's sew_regions; a lone
    face is a shell of one face, as OCCT's splitter leaves a shell's pieces shells)"""
    if len(faces) < 2:
        return [ShellNode(kb_.face_sheet(f)) for f in faces]
    k, K = _nk()
    try:
        regions = k.sew_regions(K, [kb_.face_sheet(f)._shape for f in faces], 1e-6)
    except kb_.KernelError as e:
        raise kb_.refused("sew", e) from None
    return [ShellNode(kb_.face_sheet(faces[idx[0]])) if len(idx) == 1 else ShellNode(kb_._wrap_body(r.shape))
            for r, idx in regions]


# ----------------------------------------------------------------------------- curves


def _split_edge(edge: EdgeNode, tool) -> list:
    from ._intersect import _sub_edge, _target

    k, K = _nk()
    pieces = [(pk, list(v)) for pk, v in edge.pieces]
    try:
        if isinstance(tool, Plane):
            us = k.curve_split_params(K, pieces, (tuple(tool.origin), tuple(tool.z_dir)))
        else:
            us = k.curve_split_params(K, pieces, None, [_target(l) for l in _leaves(tool.wrapped)])
    except kb_.KernelError as e:
        raise kb_.refused("split", e) from None
    us = [u for u in us if 1e-9 < u < 1 - 1e-9]
    if not us:
        return [edge]
    cuts = [0.0] + us + [1.0]
    return [_sub_edge(edge, a, b) for a, b in zip(cuts, cuts[1:]) if b - a > 1e-12]


def _join_edges(edges: list) -> list:
    from .one_d import Edge, Wire

    if not edges:
        return []
    # the pieces of a wire are wires, a lone edge included
    return [w.wrapped for w in Wire.combine([Edge(e) for e in edges])]


def _sort_edges(edges, tool):
    tops, bottoms = [], []
    sides = _tool_sides(tool, [kb_.curve(e).point_at(0.5) for e in edges]) if edges else []
    for e, s in zip(edges, sides):
        (tops if s >= 0 else bottoms).append(e)
    return tops, bottoms


# ----------------------------------------------------------------------------- entry


def split(shape: Any, tools: Sequence[Any], together: bool = False) -> tuple[list, list]:
    """(top pieces, bottom pieces) as nodes; with several tools, or together (Keep.ALL), every piece is in
    the first list (a shell's or wire's pieces joined where they connect, as the kernel leaves them)"""
    leaves = _leaves(shape.wrapped)
    size = max(1.0, BoundBox(shape).diagonal * 4)
    tops: list = []
    bottoms: list = []
    for leaf in leaves:
        t, b = _split_leaf(leaf, tools, size, together)
        tops += t
        bottoms += b
    return tops, bottoms


def _split_leaf(leaf, tools, size, together=False):
    k = leaf.kind
    several = len(tools) > 1 or together
    if k == "solid":
        if not several:
            tool = tools[0]
            return _split_solid_by_plane(leaf, tool, size) if isinstance(tool, Plane) else \
                _split_solid_by_sheet(leaf, tool)
        if len(tools) > 1 and not all(isinstance(t, Plane) for t in tools):
            return _split_solid_by_meeting_tools(leaf, [_tool_faces(t, leaf, size) for t in tools]), []
        pieces = [leaf]
        for tool in tools:
            nxt = []
            for p in pieces:
                t, b = _split_solid_by_plane(p, tool, size) if isinstance(tool, Plane) else \
                    _split_solid_by_sheet(p, tool)
                nxt += t + b
            pieces = nxt
        return pieces, []
    if k in ("face", "shell"):
        faces = [leaf] if k == "face" else kb_.body_faces(leaf.body)
        if not several:
            t, b = [], []
            for f in faces:
                ft, fb = _split_face(f, tools[0], size)
                t += ft
                b += fb
            return (_join_faces(t), _join_faces(b)) if k == "shell" else (t, b)
        for tool in tools:
            nxt = []
            for f in faces:
                t, b = _split_face(f, tool, size)
                nxt += t + b
            faces = nxt
        return (_join_faces(faces) if k == "shell" else faces), []
    if k in ("edge", "wire"):
        edges = [leaf] if k == "edge" else list(leaf.edges)
        for tool in tools:
            edges = [p for e in edges for p in _split_edge(e, tool)]
        if several:
            return (_join_edges(edges) if k == "wire" else edges), []
        t, b = _sort_edges(edges, tools[0])
        if k == "wire":
            return _join_edges(t), _join_edges(b)
        return t, b
    raise NotImplementedError("Vertices cannot be split.")


# ----------------------------------------------------------------------------- several tools that meet (general fuse)


def _tool_faces(tool, leaf, size: float) -> list:
    """The faces of a tool (a plane as a square on it, centred where the leaf's centre projects onto it and
    reaching past the leaf)"""
    from .two_d import Face

    if isinstance(tool, Plane):
        lo, hi = kb_.node_bbox(leaf)
        centre = Vector(*[(lo[i] + hi[i]) / 2 for i in range(3)])
        foot = centre - tool.z_dir * (centre - tool.origin).dot(tool.z_dir)
        square = Face.make_rect(2 * size, 2 * size, Plane(foot, tool.x_dir, tool.z_dir))
        return [square.wrapped]
    out = []
    for l in _leaves(tool.wrapped):
        if l.kind == "face":
            out.append(l)
        elif l.kind in ("shell", "solid"):
            out += kb_.body_faces(l.body)
    return out


def _inside_pieces(pieces: list, leaf) -> list:
    """The parts of the pieces inside a solid: the kernel's common of each piece's sheet with the solid (a
    piece lying on the solid's boundary bounds no part of it and is left out)"""
    from ._intersect import _coplanar

    boundary = kb_.body_faces(leaf.body)
    lo, hi = kb_.node_bbox(leaf)
    kept = []
    for p in pieces:
        if not _overlap(kb_.node_bbox(p), (lo, hi)):
            continue
        if any(_coplanar(p, sf) for sf in boundary) and kb_._kbody.classify(leaf.body, _face_point(p)) != "inside":
            continue
        try:
            body = kb_.NK().boolean("common", kb_.face_sheet(p)._shape, [leaf.body._shape]).shape
        except kb_.KernelError as e:
            if e.code == "Empty":
                continue
            raise kb_.refused("split", e) from None
        S = kb_.Sheet(body)
        kept += [x for x in kb_.body_faces(S) if kb_.face_props(x)[0] > 1e-12] if S._faces else []
    return kept


def _overlap(a, b, tol: float = 1e-6) -> bool:
    (alo, ahi), (blo, bhi) = a, b
    return all(alo[i] <= bhi[i] + tol and blo[i] <= ahi[i] + tol for i in range(3))


def _cut_by_each_other(per_tool: list[list]) -> list[list]:
    """Each tool's pieces cut where another tool's pieces cross them (OCCT's splitter intersects its tools
    with each other before it splits by them)"""
    from .two_d import Face

    boxes = [[kb_.node_bbox(g) for g in ps] for ps in per_tool]
    out = []
    for i, own in enumerate(per_tool):
        pieces = list(own)
        for j, others in enumerate(per_tool):
            if j == i:
                continue
            for g, gbox in zip(others, boxes[j]):
                nxt = []
                for p in pieces:
                    if _overlap(kb_.node_bbox(p), gbox):
                        t, b = _split_face(p, Face(g), 1.0)
                        nxt += t + b
                    else:
                        nxt.append(p)
                pieces = nxt
        out.append(pieces)
    return out


_SAMPLES = (0.25, 0.5, 0.75)


class _Rims:
    """The edges of the pieces inside a solid, which lie on its boundary, and which other pieces run along"""

    TOL = 1e-6

    def __init__(self, pieces: list, leaf):
        from .composite import Compound
        from .two_d import Face

        self.edges = {id(p): Face(p).edges() for p in pieces}
        self.rims = {id(p): Compound(self.edges[id(p)]) for p in pieces}
        self.points = {}
        self.on_boundary = {}
        for p in pieces:
            for e in self.edges[id(p)]:
                pts = [e.position_at(t) for t in _SAMPLES]
                self.points[id(e)] = pts
                self.on_boundary[id(e)] = all(kb_._kbody.classify(leaf.body, tuple(q)) == "boundary" for q in pts)

    def inner_edges(self, p) -> list:
        """The edges of a piece that do not lie on the solid's boundary"""
        return [e for e in self.edges[id(p)] if not self.on_boundary[id(e)]]

    def runs_along(self, q, e) -> bool:
        """Does an edge of piece q run along edge e (of another piece)?"""
        return all(self.rims[id(q)].distance_to(x) <= self.TOL for x in self.points[id(e)])


def _dividing(pieces: list, rims: _Rims) -> list:
    """The pieces that can bound a part of the solid: those left when every piece with an edge that ends in
    the solid's material (an edge neither on the solid's boundary nor along an edge of another piece left) is
    taken away, over and over (OCCT's builder leaves such a dangling face out of the solids it builds)"""
    left = list(pieces)
    while True:
        dangling = [p for p in left
                    if any(not any(rims.runs_along(q, e) for q in left if q is not p) for e in rims.inner_edges(p))]
        if not dangling:
            return left
        left = [p for p in left if not any(p is d for d in dangling)]


def _grown_sheet(left: list, rims: _Rims, tool_of: dict) -> list:
    """A sheet of pieces that divides the solid: from the first piece, across every edge inside the solid to
    one piece running along it (one of the same tool first, then in order), until each such edge of the
    sheet has a piece of the sheet on its other side. Where three or more pieces meet along an edge, the
    sheet takes one way through and the pieces left split the parts later"""
    sheet = [left[0]]
    while True:
        grown = False
        for p in list(sheet):
            for e in rims.inner_edges(p):
                if any(rims.runs_along(q, e) for q in sheet if q is not p):
                    continue
                ahead = [q for q in left if not any(q is s for s in sheet) and rims.runs_along(q, e)]
                if not ahead:
                    continue
                ahead.sort(key=lambda q: tool_of[id(q)] != tool_of[id(p)])
                sheet.append(ahead[0])
                grown = True
                break
            if grown:
                break
        if not grown:
            return sheet


def _sheet_of(pieces: list):
    sheets = [kb_.face_sheet(p)._shape for p in pieces]
    return sheets[0] if len(sheets) == 1 else kg.sew(sheets, 1e-6)[0]


def _split_solid_by_sheet_body(leaf, sheet):
    k, K = _nk()
    try:
        back, front = k.split_solid_by_sheet(K, leaf.body._shape, sheet)
    except kb_.KernelError as e:
        raise kb_.refused("split", e) from None
    return [n for r in front for n in _solids(r.shape)], [n for r in back for n in _solids(r.shape)]


def _cells(leaf, pieces: list, tool_of: dict) -> list:
    """The parts of a solid that pieces inside it (cut by each other) divide it into: of the pieces that can
    bound a part, a sheet grown from the first splits it, and each part goes on with the pieces left, those
    inside it; a sheet that does not divide it (it lies in the material) is left out of the parts"""
    rims = _Rims(pieces, leaf)
    left = _dividing(pieces, rims)
    while left:
        sheet = _grown_sheet(left, rims, tool_of)
        rest = [p for p in left if not any(p is s for s in sheet)]
        tops, bottoms = _split_solid_by_sheet_body(leaf, _sheet_of(sheet))
        if tops and bottoms:
            if not rest:
                return tops + bottoms
            out = []
            for part in tops + bottoms:
                inside = []
                for p in rest:
                    parts = _inside_pieces([p], part)
                    for q in parts:
                        tool_of[id(q)] = tool_of[id(p)]
                    inside += parts
                out += _cells(part, inside, tool_of) if inside else [part]
            return out
        left = _dividing(rest, rims)
    return [leaf]


def _split_solid_by_meeting_tools(leaf, per_tool: list[list]) -> list:
    """The parts of a solid that the tools' faces (per tool) divide it into, as OCCT's splitter makes them:
    the faces' parts inside it, cut by each other, split it into cells"""
    inside = _cut_by_each_other([_inside_pieces(pieces, leaf) for pieces in per_tool])
    tool_of = {id(p): i for i, ps in enumerate(inside) for p in ps}
    pieces = [p for ps in inside for p in ps]
    return _cells(leaf, pieces, tool_of) if pieces else [leaf]


def split_solid_by_faces(leaf, tools: Sequence[Any]) -> list:
    """The parts of a solid (a node) that several tools (planes or shapes) divide it into, as OCCT's
    splitter makes them"""
    lo, hi = kb_.node_bbox(leaf)
    size = max(1.0, 4 * sum((hi[i] - lo[i]) ** 2 for i in range(3)) ** 0.5)
    return _split_solid_by_meeting_tools(leaf, [_tool_faces(t, leaf, size) for t in tools])

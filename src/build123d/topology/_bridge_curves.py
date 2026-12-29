"""
Edge and wire nodes that carry their curve with its native parameter, for the faber backend of build123d.

A ``CurveEdgeNode`` is an ``EdgeNode`` whose kernel pieces are derived from an exact curve
(``_curves1d``, a kernel curve handle) trimmed to [u0, u1], with an orientation: ``fwd`` False means the
edge runs from u1 to u0 (the curve and range stay as they are, as a reversed edge does). ``pieces`` are
always in the order the edge runs, as every ``EdgeNode``'s are, so the rest of the backend reads these
edges unchanged. Pieces, lengths, transforms and joins are kernel calls (ICadKernel, step 6b-curves).

``as_curve_node`` turns any edge node (e.g. read from a kernel body) into one.

A ``OrientedWireNode`` is a ``WireNode`` with an orientation flag: a reversed wire lists its edges the
other way round, each reversed.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from build123d._knodes import EdgeNode, WireNode

from . import _curves1d as c1
from . import _curves1d_ops as ops

_EDGE_PIECES = EdgeNode.pieces      # the base slot


class CurveEdgeNode(EdgeNode):
    # pln: the unit normal of the plane the edge was made on, as an OCCT edge keeps a curve on that plane's
    # surface (a pcurve) - an edge of a 2D offset does - or None. It moves with the edge and stays through
    # reversal; a planar face built on edges that all keep one plane lies on that plane, facing its normal
    # (BRepLib_FindSurface takes the surface the edges share before fitting a plane to them).
    __slots__ = ("crv", "u0", "u1", "_len", "_ends", "_at", "_box", "_dn", "pln")

    def __init__(self, crv, u0: float, u1: float, fwd: bool = True, src=None) -> None:
        # pylint: disable=super-init-not-called
        self.crv = crv
        self.u0, self.u1 = float(u0), float(u1)
        self.fwd = fwd
        self.src = src
        self._curve = None
        self._len = None
        self._ends = None
        self._at = None
        self._box = None
        self._dn = None
        self.pln = None
        _EDGE_PIECES.__set__(self, None)

    @property
    def span(self) -> tuple:
        """(kernel curve, u0, u1, fwd): the span as the kernel's curve queries take it"""
        return (self.crv.h, self.u0, self.u1, self.fwd)

    @property
    def pieces(self):
        pc = _EDGE_PIECES.__get__(self, CurveEdgeNode)
        if pc is None:
            pc = tuple((k, list(v)) for k, v in c1.call("curve_pieces", [self.span])[0])
            _EDGE_PIECES.__set__(self, pc)
        return pc

    @pieces.setter
    def pieces(self, value):
        _EDGE_PIECES.__set__(self, value)

    # geometry -------------------------------------------------------------

    def ends(self) -> tuple:
        """(start, end) points as the edge runs (read from the kernel once)"""
        if self._ends is None:
            a, b = (self.u0, self.u1) if self.fwd else (self.u1, self.u0)
            pts = self.crv.ev([a, b])[:, 0].tolist()
            self._ends = (tuple(pts[0]), tuple(pts[1]))
        return self._ends

    def point_at(self, fraction: float) -> tuple:
        """The point at an arc-length fraction as the edge runs (build123d's position_at; read from the
        kernel once per fraction)"""
        if self._at is None:
            self._at = {}
        p = self._at.get(fraction)
        if p is None and fraction in (0.0, 1.0):
            return self.ends()[0 if fraction == 0.0 else 1]
        if p is None and fraction == 0.5 and _body_of(self) is not None:
            p = _body_values(_body_of(self), "mids")[self.src[1]]
        if p is None:
            (_, p), = c1.call("span_points_at_fractions", self.span, [fraction])
            if len(self._at) < 16:
                self._at[fraction] = p
        return p

    def dn(self, u: float, order: int) -> list:
        """[point, first, ... order-th derivative] of the curve at native parameter u (read from the kernel once
        per parameter and order; at either end of the span both ends are read in one call)"""
        if self._dn is None:
            self._dn = {}
        hit = self._dn.get((u, order))
        if hit is None:
            us = [self.u0, self.u1] if u in (self.u0, self.u1) else [u]
            rows = self.crv.ev(us, order).tolist()
            for uu, row in zip(us, rows):
                if len(self._dn) < 16:
                    self._dn[(uu, order)] = [tuple(r) for r in row]
            hit = self._dn.get((u, order)) or [tuple(r) for r in rows[us.index(u)]]
        return hit

    def abscissa(self) -> ops.Abscissa:
        return ops.Abscissa(self.crv, self.u0, self.u1)

    @property
    def length(self) -> float:
        if self._len is None:
            P = _body_of(self)
            self._len = _body_values(P, "lengths")[self.src[1]] if P is not None else c1.call("span_lengths", [self.span])[0]
        return self._len

    def bbox(self) -> tuple:
        """(xmin, ymin, zmin, xmax, ymax, zmax) of the edge (the kernel's span_bboxes; a body's edges read at once)"""
        if self._box is None:
            P = _body_of(self)
            self._box = _body_values(P, "boxes")[self.src[1]] if P is not None else c1.call("span_bboxes", [self.span])[0]
        return self._box

    def oriented(self, fwd: bool) -> "CurveEdgeNode":
        n = CurveEdgeNode(self.crv, self.u0, self.u1, fwd, self.src)
        n._len, n._box, n._dn = self._len, self._box, self._dn
        n.pln = self.pln
        if self._ends is not None:
            n._ends = self._ends if fwd == self.fwd else (self._ends[1], self._ends[0])
        return n

    def transformed(self, m4) -> "CurveEdgeNode":
        """The edge moved by a row-vector 4x4 (any affine map)"""
        from ._bridge import _placement

        crv, a, b = self.crv.transformed_span(_placement(m4), self.u0, self.u1)
        n = CurveEdgeNode(crv, a, b, self.fwd)
        if self.pln is not None:
            # the plane's axis moves as a direction does (OCCT transforms a Geom_Plane's axis)
            x, y, z = self.pln
            d = [x * m4[0][i] + y * m4[1][i] + z * m4[2][i] for i in range(3)]
            s = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) ** 0.5
            n.pln = (d[0] / s, d[1] / s, d[2] / s)
        return n

    def __repr__(self) -> str:
        return f"CurveEdgeNode({self.crv.kind}, [{self.u0:.6g}, {self.u1:.6g}], {'F' if self.fwd else 'R'})"

def _body_of(n) -> object:
    """The fork body a curve node was read from (its geometry is that body edge's), else None"""
    src = n.src
    if src is not None and isinstance(getattr(src[0], "_cache", None), dict) and hasattr(src[0], "_edge_curve_data"):
        return src[0]
    return None


def _body_values(P, what: str) -> list:
    """Per edge of a body: "lengths", "mids" (the point at half the length) or "boxes", for all its edges in
    one kernel call (cached on the body; none depends on the direction an edge is read in)"""
    key = "c6_vals_" + what
    hit = P._cache.get(key)
    if hit is None:
        spans = [(s[0][0], s[1], s[2], s[3]) for s in _body_spans(P, True)]
        if what == "lengths":
            hit = [e.length for e in P._edges]      # the body's edge columns (no call of its own)
        elif what == "mids":
            hit = [tuple(row[0][1]) for row in c1.call("spans_points_at_fractions", spans, [0.5])]
        else:
            hit = [tuple(b) for b in c1.call("span_bboxes", spans)]
        P._cache[key] = hit
    return hit


def span_lengths(nodes) -> list:
    """Lengths of curve nodes (one kernel call for the uncached ones)"""
    todo = [n for n in nodes if n._len is None]
    if todo:
        for n, ln in zip(todo, c1.call("span_lengths", [n.span for n in todo])):
            n._len = ln
    return [n._len for n in nodes]


def join_bsplines(nodes) -> c1.BSpline:
    """One B-spline through curve nodes end to end, each as it runs (parameters laid end to end)"""
    return c1.wrap(c1.call("curve_join", [n.span for n in nodes]))


def _node_of(span, src=None) -> CurveEdgeNode:
    """A curve node for one of the kernel's spans ((curve, info), u0, u1, fwd, start, end)"""
    c, u0, u1, fwd, a, b = span
    n = CurveEdgeNode(c1.wrap(c), u0, u1, fwd, src)
    n._ends = (a, b)
    return n


def set_pieces(n: CurveEdgeNode, pieces) -> None:
    """Give a curve node the pieces it runs as (already read from the kernel), so reading them costs nothing"""
    _EDGE_PIECES.__set__(n, tuple((k, list(v)) for k, v in pieces))


def from_spans(spans, src=None) -> list:
    """Curve nodes for the kernel's spans"""
    return [_node_of(s, src) for s in spans]


def _body_spans(P, fwd: bool) -> list:
    """The spans of every edge of a body, read as running along (fwd) or against its edges: one kernel
    call per body and direction, cached on the body"""
    key = "c6_spans_fwd" if fwd else "c6_spans_rev"
    spans = P._cache.get(key)
    if spans is None:
        from ._bridge import exact_pieces

        pieces = exact_pieces(P)
        spans = P._cache[key] = c1.call("curve_spans_from_pieces", [list(p) for p in pieces], [fwd] * len(pieces), True)
    return spans


def as_curve_node(node: EdgeNode) -> CurveEdgeNode:
    """The curve form of any edge node (cached nothing: build once in Edge.__init__); a body's edge from
    the body's spans, read for all its edges at once"""
    if isinstance(node, CurveEdgeNode):
        return node
    if not isinstance(node, EdgeNode):
        raise ValueError(f"not an edge: a {getattr(node, 'kind', type(node).__name__)}")
    src = node.src
    if src is not None and isinstance(getattr(src[0], "_cache", None), dict) and hasattr(src[0], "_edge_curve_data"):
        out = _node_of(_body_spans(src[0], bool(node.fwd))[src[1]], src)
    else:
        (out,) = from_spans(c1.call("curve_spans_from_pieces", [list(node.pieces)], [bool(node.fwd)]), src)
    _EDGE_PIECES.__set__(out, tuple((k, list(v)) for k, v in node.pieces))
    out.loc = getattr(node, "loc", None) if _has_loc(node) else None
    return out

def as_curve_nodes(nodes) -> list:
    """The curve forms of edge nodes, the ones needing the kernel converted in one call"""
    out = list(nodes)
    todo = [i for i, n in enumerate(out) if not isinstance(n, CurveEdgeNode)
            and not (n.src is not None and isinstance(getattr(n.src[0], "_cache", None), dict)
                     and hasattr(n.src[0], "_edge_curve_data"))]
    if len(todo) > 1:
        spans = c1.call("curve_spans_from_pieces", [list(out[i].pieces) for i in todo], [bool(out[i].fwd) for i in todo])
        for i, sp in zip(todo, spans):
            node = out[i]
            n = _node_of(sp, node.src)
            _EDGE_PIECES.__set__(n, tuple((k, list(v)) for k, v in node.pieces))
            n.loc = getattr(node, "loc", None) if _has_loc(node) else None
            out[i] = n
    return [as_curve_node(n) for n in out]


def _has_loc(node) -> bool:
    try:
        node.loc  # noqa: B018
        return True
    except AttributeError:
        return False


class OrientedWireNode(WireNode):
    __slots__ = ("fwd", "listed")

    def __init__(self, edges, fwd: bool = True, listed=None) -> None:
        super().__init__(edges)
        self.fwd = fwd
        # the order the edges were given in (OCCT's wire keeps it: its vertices are met in that order and
        # a joint is the vertex of the edge given first), by edge as they run; None: as they run
        self.listed = listed

    def transformed(self, m4) -> "OrientedWireNode":
        from ._bridge import _transform

        return OrientedWireNode([_transform(e, m4) for e in self.edges], self.fwd, self.listed)


def wire_fwd(node) -> bool:
    return getattr(node, "fwd", True)


def shared_plane(nodes):
    """The normal of the plane every one of the edge nodes was made on (``CurveEdgeNode.pln``), None when
    one was made on none or two on different planes"""
    out = None
    for n in nodes:
        p = getattr(n, "pln", None)
        if p is None or (out is not None and p != out):
            return None
        out = p
    return out


def node_pieces(nodes) -> list:
    """The pieces of curve nodes as they run, the ones not read yet fetched in one kernel call"""
    todo = [n for n in nodes if _EDGE_PIECES.__get__(n, CurveEdgeNode) is None]
    if todo:
        for n, pcs in zip(todo, c1.call("curve_pieces", [n.span for n in todo])):
            set_pieces(n, pcs)
    return [n.pieces for n in nodes]


class PieceChain:
    """Edges end to end as the pieces the kernel's constructors take (data()), with their ends: what the
    sweeps, lofts and surface constructors read of a wire. Holds values; computes nothing."""

    __slots__ = ("_nodes", "_pieces")

    def __init__(self, nodes) -> None:
        self._nodes = list(nodes)
        self._pieces = [(k, list(v)) for pcs in node_pieces(self._nodes) for k, v in pcs]

    @property
    def pieces(self) -> list:
        return [(k, list(v)) for k, v in self._pieces]

    def data(self) -> list:
        return self.pieces

    @property
    def start(self):
        return self._nodes[0].ends()[0]

    @property
    def end(self):
        return self._nodes[-1].ends()[1]

    @property
    def closed(self) -> bool:
        import math  # pylint: disable=import-outside-toplevel

        return math.dist(self.start, self.end) < 1e-6


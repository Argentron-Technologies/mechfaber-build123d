"""
build123d topology

name: constrained_lines.py
by:   Gumyr (upstream); faber backend rewrite

desc:

Topology-level geometric constraint functions for building planar circular arcs and lines tangent
to curves, through points, centred on a locus or at an orientation, on Plane.XY.

Upstream solves these with OCCT's Geom2dGcc family. Here the active kernel solves them
(ICadKernel ``tangent_arcs`` / ``tangent_lines``): this module only packs the arguments (points,
edge curves and their qualifiers) and wraps the solutions as edges. The public behaviour
(solutions, qualifiers, trimming to the edges, the arcs built from the solutions) follows upstream.

license:

    Copyright 2025 Gumyr

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
"""

from __future__ import annotations

from math import tau
from typing import TYPE_CHECKING, Callable

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError

from build123d.build_enums import Sagitta, Tangency
from build123d.geometry import TOLERANCE, Axis, Vector

from . import _curves1d as c1
from . import _kbody
from ._bridge_curves import CurveEdgeNode
from .shape_core import ShapeList
from .zero_d import Vertex

if TYPE_CHECKING:
    from build123d.topology.one_d import Edge  # pragma: no cover

_QUALIFIER = {
    Tangency.UNQUALIFIED: "unqualified",
    Tangency.ENCLOSING: "enclosing",
    Tangency.ENCLOSED: "enclosed",
    Tangency.OUTSIDE: "outside",
}
_PICK = {Sagitta.SHORT: "short", Sagitta.LONG: "long", Sagitta.BOTH: "both"}


def _xy(p) -> tuple[float, float]:
    if hasattr(p, "X") and callable(getattr(p, "X")):
        return (float(p.X()), float(p.Y()))
    if hasattr(p, "X"):
        return (float(p.X), float(p.Y))
    return (float(p[0]), float(p[1]))


class _Circ2d:
    """A circle in the XY plane, counter clockwise from +X (upstream's test API)"""

    def __init__(self, center, radius):
        self.c = _xy(center)
        self.r = float(radius)

    def Location(self):  # noqa: N802
        return self.c

    def Radius(self):  # noqa: N802
        return self.r


# ---------------------------
# Arguments and results
# ---------------------------

def _pieces(edge) -> list:
    return [(k, [float(x) for x in v]) for k, v in edge._node().pieces]


def _as_gcc_arg(obj, constaint: Tangency):
    """(argument, pieces, first, last, is_edge) for an Edge or a point; the argument as the kernel takes it"""
    if not obj:
        raise TypeError("Can't create a qualified curve from empty edge")
    if isinstance(obj, Vector):
        return ("point", (obj.X, obj.Y)), None, None, None, False
    pieces = _pieces(obj)
    return ("curve", pieces, _QUALIFIER[constaint]), pieces, 0.0, 1.0, True


def _edge_to_qualified_2d(edge, position_constaint: Tangency):
    """(qualified argument, pieces, first, last, argument) of an edge node (upstream's test API)"""
    from .one_d import Edge

    arg, pieces, first, last, _ = _as_gcc_arg(Edge(edge), position_constaint)
    return arg, pieces, first, last, arg


def _param_in_trim(u, first, last, h2d) -> bool:
    """Upstream's test API: [first, last] with tolerance (the trim tests themselves are the kernel's)"""
    if u is None or first is None or last is None or h2d is None:
        raise TypeError("Invalid parameters to _param_in_trim")
    return first - TOLERANCE <= u <= last + TOLERANCE


def _tangent_tuples(tangencies):
    return [t if isinstance(t, tuple) else (t, Tangency.UNQUALIFIED) for t in tangencies]


def _arc_node(cx: float, cy: float, r: float, start: float, end: float, forward: bool) -> CurveEdgeNode:
    return CurveEdgeNode(c1.Circle((cx, cy, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), r), start, end, forward)


def _two_arc_edges_from_params(circ: _Circ2d, u1: float, u2: float) -> list:
    """Upstream's test API: both arcs of the circle from u1 to u2 (the forward one, then its complement run
    backwards); none when the two angles coincide"""
    d = (u2 - u1) % tau
    if d <= TOLERANCE or tau - d <= TOLERANCE:
        return ShapeList()
    a, b = u1 % tau, u2 % tau
    return [_arc_node(*circ.c, circ.r, a, a + d, True), _arc_node(*circ.c, circ.r, b, b + tau - d, False)]


def _edge_from_line(p1, p2) -> CurveEdgeNode:
    """A finite line edge on XY between two 2D points"""
    a, b = Vector(*_xy(p1)), Vector(*_xy(p2))
    ln = (b - a).length
    if not ln >= 1e-12:
        raise RuntimeError("Failed to build edge from line contacts")
    return CurveEdgeNode(c1.Line((a.X, a.Y, 0.0), (b.X - a.X, b.Y - a.Y, 0.0)), 0.0, ln)


def _solve(fn, *args):
    """A kernel solve; no solution at all is upstream's RuntimeError"""
    try:
        return fn(_kbody.kernel(), *args)
    except KernelError as e:
        if e.code == "Empty":
            raise RuntimeError(e.message) from None
        raise


def _arcs(args, spec, arc_ends, sagitta, edge_factory) -> ShapeList:
    arcs = _solve(_native.tangent_arcs, args, spec, tuple(arc_ends), _PICK[sagitta])
    return ShapeList([edge_factory(_arc_node(*a)) for a in arcs])


# ---------------------------
# Circle solvers
# ---------------------------

def _make_2tan_rad_arcs(*tangencies, radius: float, sagitta: Sagitta = Sagitta.SHORT,
                        arc_ends: tuple[int, int] = (0, 1), edge_factory: Callable) -> ShapeList:
    """All planar circular arcs of a given radius tangent to curves / through points on XY"""
    args = [_as_gcc_arg(*t)[0] for t in _tangent_tuples(tangencies)]
    return _arcs(args, ("radius", float(radius)), arc_ends, sagitta, edge_factory)


def _make_2tan_on_arcs(*tangencies, center_on, sagitta: Sagitta = Sagitta.SHORT,
                       arc_ends: tuple[int, int] = (0, 1), edge_factory: Callable) -> ShapeList:
    """All planar circular arcs tangent to two objects whose centre lies on a locus, on XY"""
    args = [_as_gcc_arg(*t)[0] for t in _tangent_tuples(tangencies)]
    on = center_on[0] if isinstance(center_on, tuple) else center_on
    return _arcs(args, ("centre_on", _pieces(on)), arc_ends, sagitta, edge_factory)


def _make_3tan_arcs(*tangencies, sagitta: Sagitta = Sagitta.SHORT, arc_ends: tuple[int, int] = (0, 1),
                    edge_factory: Callable) -> ShapeList:
    """Planar circular arc(s) on XY tangent to three objects"""
    args = [_as_gcc_arg(*t)[0] for t in _tangent_tuples(tangencies)]
    return _arcs(args, ("free",), arc_ends, sagitta, edge_factory)


def _make_tan_cen_arcs(tangency, *, center, edge_factory: Callable) -> ShapeList:
    """Full circles on XY with a fixed centre, tangent to a curve or through a point"""
    obj, qual = tangency if isinstance(tangency, tuple) else (tangency, Tangency.UNQUALIFIED)
    if isinstance(center, Vertex):
        c = Vector(center) + (center.position if center.position is not None else Vector(0, 0))
    else:
        c = Vector(center)
    args = [_as_gcc_arg(obj, qual)[0]]
    return _arcs(args, ("centre", (c.X, c.Y)), (0, 0), Sagitta.SHORT, edge_factory)


def _make_tan_on_rad_arcs(tangency, *, center_on, radius: float, edge_factory: Callable) -> ShapeList:
    """Full circles on XY of a radius, tangent to a curve or through a point, centred on a locus"""
    from .one_d import Edge

    obj, qual = tangency if isinstance(tangency, tuple) else (tangency, Tangency.UNQUALIFIED)
    on = center_on[0] if isinstance(center_on, tuple) else center_on
    if not isinstance(on, Edge):
        raise TypeError("center_on must be an Edge (line/circle/curve) for TanOnRad.")
    args = [_as_gcc_arg(obj, qual)[0]]
    return _arcs(args, ("centre_on_radius", _pieces(on), float(radius)), (0, 0), Sagitta.SHORT, edge_factory)


# -----------------------------------------------------------------------------
# Line solvers
# -----------------------------------------------------------------------------

def _lines(arg, spec, edge_factory) -> ShapeList:
    lines = _solve(_native.tangent_lines, arg, spec)
    return ShapeList([edge_factory(_edge_from_line(ln[:2], ln[2:])) for ln in lines])


def _make_2tan_lines(tangency1, tangency2, *, edge_factory: Callable) -> ShapeList:
    """Line(s) tangent to two curves, or to a curve and through a point"""
    obj, qual = tangency1 if isinstance(tangency1, tuple) else (tangency1, Tangency.UNQUALIFIED)
    a = _as_gcc_arg(obj, qual)[0]
    if isinstance(tangency2, Vector):
        b = ("point", (tangency2.X, tangency2.Y))
    else:
        obj2, qual2 = tangency2 if isinstance(tangency2, tuple) else (tangency2, Tangency.UNQUALIFIED)
        b = _as_gcc_arg(obj2, qual2)[0]
    return _lines(a, ("tangent", b), edge_factory)


def _make_tan_oriented_lines(tangency, reference: Axis, angle: float, *, edge_factory: Callable) -> ShapeList:
    """Line(s) tangent to a curve at an angle to a reference Axis, from the tangency to the axis"""
    obj, qual = tangency if isinstance(tangency, tuple) else (tangency, Tangency.UNQUALIFIED)
    if abs(abs(reference.direction.Z) - 1) < TOLERANCE:
        raise ValueError("reference Axis can't be perpendicular to Plane.XY")
    a = _as_gcc_arg(obj, qual)[0]
    o, d = reference.position, reference.direction
    return _lines(a, ("angle", (o.X, o.Y), (d.X, d.Y), float(angle)), edge_factory)

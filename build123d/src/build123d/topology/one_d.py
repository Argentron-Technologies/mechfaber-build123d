"""
build123d topology

name: one_d.py
by:   Gumyr (upstream); faber backend port of the kernel-facing parts

desc:
    Edge and Wire. An Edge holds an exact curve with its native parameter, trimmed to a range and
    oriented (``_bridge_curves.CurveEdgeNode``); a Wire holds ordered Edges and an orientation.
    The methods follow build123d 0.14.0 (src/build123d/topology/one_d.py) line by line where they
    can: the curve geometry it asked of OCCT (adaptors, abscissa, projection, interpolation, frames,
    intersections, recognition, merging, chaining) is asked of the active kernel instead (ICadKernel,
    step 6b-curves: ``_curves1d`` handles, ``_native.curve_*``); nothing is computed here.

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

import copy
import math
import warnings
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import combinations, groupby
from math import atan2, ceil, copysign, cos, floor, inf, isclose, pi, radians
from typing import Any, NamedTuple
from typing import cast as tcast

import numpy as np
from typing_extensions import Self, deprecated

from build123d._gp import gp_Pnt, gp_Vec
from build123d._knodes import CompoundNode, EdgeNode, Node, VertexNode, WireNode
from build123d.build_enums import (
    AngularDirection,
    CenterOf,
    ContinuityLevel,
    Convexity,
    FrameMethod,
    GeomType,
    Hit,
    Keep,
    Kind,
    PositionMode,
    Sagitta,
    Select,
    Side,
    Tangency,
    Unit,
)
from build123d.geometry import (
    DEG2RAD,
    TOL_DIGITS,
    TOLERANCE,
    Axis,
    Color,
    Location,
    Plane,
    Vector,
    VectorLike,
    logger,
)

from . import _bridge as kb_
from . import _curves1d as c1
from . import _curves1d_ops as ops
from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError
from ._bridge_curves import (
    CurveEdgeNode,
    OrientedWireNode,
    PieceChain,
    as_curve_node,
    as_curve_nodes,
    from_spans,
    join_bsplines,
    shared_plane,
    span_lengths,
    wire_fwd,
)
from .shape_core import _CLS, Shape, ShapeList, SkipClean, _leaves, _mark_vertices
from .utils import isclose_b
from .zero_d import Vertex

INFINITE = 2e100           # the range of an unbounded line, as OCCT's Precision::Infinite


def _v(p) -> tuple[float, float, float]:
    return tuple(float(x) for x in Vector(p))


def _pnt(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


# ----------------------------------------------------------------------------- adaptors

class EdgeAdaptor:
    """The curve of an edge with its native parameter: what ``Edge.geom_adaptor()`` gives (upstream: an
    OCCT BRepAdaptor_Curve). Value / D1 / DN take the native parameter."""

    def __init__(self, node: CurveEdgeNode):
        self._n = node
        self.crv = node.crv

    def FirstParameter(self) -> float:  # noqa: N802
        return self._n.u0

    def LastParameter(self) -> float:  # noqa: N802
        return self._n.u1

    def Value(self, u: float) -> gp_Pnt:  # noqa: N802
        return _pnt(self.crv.d0(u))

    def DN(self, u: float, n: int) -> gp_Vec:  # noqa: N802
        d = self.crv.dn(u, n)[n]
        return gp_Vec(*d)

    def D1(self, u, *args):  # noqa: N802
        p, d = self.crv.dn(u, 1)
        return _pnt(p), gp_Vec(*d)

    def IsPeriodic(self) -> bool:  # noqa: N802
        return self.crv.periodic

    def Period(self) -> float:  # noqa: N802
        return self.crv.period

    def IsClosed(self) -> bool:  # noqa: N802
        return c1.dist(self.crv.d0(self._n.u0), self.crv.d0(self._n.u1)) <= TOLERANCE

    def GetType(self) -> GeomType:  # noqa: N802
        return _geom_type_of(self.crv)

    def Continuity(self) -> int:  # noqa: N802
        return self.crv.continuity()

    # the curve's defining data, by kind
    def Circle(self):  # noqa: N802
        return self.crv

    def Ellipse(self):  # noqa: N802
        return self.crv

    def Line(self):  # noqa: N802
        return self.crv

    def BSpline(self):  # noqa: N802
        return self.crv


class WireAdaptor:
    """The curve of a wire: its edges in order, edge i over the parameter [i, i + 1] (upstream: an OCCT
    BRepAdaptor_CompCurve)"""

    def __init__(self, nodes: list):
        self._nodes = nodes

    def FirstParameter(self) -> float:  # noqa: N802
        return 0.0

    def LastParameter(self) -> float:  # noqa: N802
        return float(len(self._nodes))

    def locate(self, U: float):
        n = len(self._nodes)
        i = int(min(max(math.floor(U), 0), n - 1))
        e = self._nodes[i]
        f = U - i
        u = e.u0 + f * (e.u1 - e.u0) if e.fwd else e.u1 - f * (e.u1 - e.u0)
        return e, u

    def param_of(self, i: int, u: float) -> float:
        e = self._nodes[i]
        span = e.u1 - e.u0
        f = (u - e.u0) / span if e.fwd else (e.u1 - u) / span
        return i + f

    def Value(self, U: float) -> gp_Pnt:  # noqa: N802
        e, u = self.locate(U)
        return _pnt(e.crv.d0(u))

    def DN(self, U: float, n: int) -> gp_Vec:  # noqa: N802
        e, u = self.locate(U)
        d = e.crv.dn(u, n)[n]
        k = (e.u1 - e.u0) * (1 if e.fwd else -1)
        return gp_Vec(*c1.mul(d, k ** n))

    def Continuity(self) -> int:  # noqa: N802
        return 0 if len(self._nodes) > 1 else self._nodes[0].crv.continuity()


def _geom_type_of(crv) -> GeomType:
    return GeomType[crv.kind]


# ----------------------------------------------------------------------------- helpers

def _edge_node(obj) -> CurveEdgeNode | None:
    if obj is None:
        return None
    if isinstance(obj, CurveEdgeNode):
        return obj
    if isinstance(obj, EdgeNode):
        return as_curve_node(obj)
    return None


def _node_point(e: CurveEdgeNode, at_end: bool) -> tuple:
    """Start (at_end False) or end point of an edge as it runs"""
    return e.ends()[1 if at_end else 0]

def _start(e):
    return _node_point(e, False)


def _end(e):
    return _node_point(e, True)


def _joined_wire(edges, before, brought) -> "Wire":
    """A wire from connected edges, with the record of what it was made from (upstream's _joined_wire: the
    record's inputs; what each rebuilt edge and vertex continues is read off the geometry, see history.py)"""
    from .history import ShapeHistory  # pylint: disable=import-outside-toplevel

    return Wire(edges)._made_by(ShapeHistory().with_inputs(before, brought))


def _reversed_node(e: CurveEdgeNode) -> CurveEdgeNode:
    return e.oriented(not e.fwd)


def _spans(nodes) -> list:
    """The kernel spans (curve, u0, u1, fwd) of curve nodes"""
    return [n.span for n in nodes]

class DrawingViewOutput(NamedTuple):
    """What :meth:`~topology.Mixin1D.drawing_view` gives back: the visible and hidden edges"""

    visible: ShapeList[Edge]
    hidden: ShapeList[Edge]


def _drop_subset_edges(edges: list, references: list | None, tolerance: float) -> list:
    """The edges without those that lie on another (on a longer kept one, or on one of references)"""
    if not edges:
        return []
    refs = None if references is None else [r._node().span for r in references]
    kept = c1.call("curve_drop_subsets", [e._node().span for e in edges], refs, tolerance)
    return [edges[i] for i in kept]


def _merge_edges(edges: list, tolerance: float) -> list:
    """The edges with every pair that lies on one curve and touches or overlaps merged"""
    if not edges:
        return []
    return [Edge(n) for n in from_spans(c1.call("curve_merge_all", [e._node().span for e in edges], tolerance))]


def _project_param(edge: "Edge", point) -> float:
    """The native parameter of the point of the edge's curve nearest to point (upstream: OCCT's
    GeomAPI_ProjectPointOnCurve on the edge's curve)"""
    (_, u, _), = c1.call("curve_nearest", [edge._node().span], [tuple(point)])
    return u

def _deflection_discretizer(nodes, deflection: float, quasi: bool) -> list:
    """[(node, param)] along the edges in order, the polygon within deflection of them (upstream:
    GCPnts_UniformDeflection / GCPnts_QuasiUniformDeflection)"""
    return [(nodes[i], u) for i, u in c1.call("curve_deflection", _spans(nodes), deflection, quasi)]


# ----------------------------------------------------------------------------- Mixin1D

class Mixin1D(Shape):
    """Methods to add to the Edge and Wire classes"""

    # ---- Properties ----

    @property
    def _dim(self) -> int:
        """Dimension of Edges and Wires"""
        return 1

    def _nodes(self) -> list[CurveEdgeNode]:
        """The edges in order (as ``edges()`` lists them), as curve nodes"""
        w = self.wrapped
        if isinstance(w, CurveEdgeNode):
            return [w]
        if isinstance(w, EdgeNode):
            return [as_curve_node(w)]
        out = []
        for leaf in _leaves(w):
            if leaf.kind == "edge":
                out.append(_edge_node(leaf))
            elif leaf.kind == "wire":
                es = as_curve_nodes(leaf.edges)
                if not wire_fwd(leaf):
                    es = [_reversed_node(e) for e in reversed(es)]
                out += es
        return out

    def _edge_nodes(self) -> list[CurveEdgeNode]:
        return self._nodes()

    def _curve(self) -> PieceChain:
        """The edges as they run, as the pieces the kernel's constructors take (one kernel call for the edges
        whose pieces are not read yet)"""
        return PieceChain(self._nodes())

    def _sample(self, n: int = 32) -> list[Vector]:
        return [self.position_at(i / n) for i in range(n + 1)]

    def _mid_mass(self) -> Vector:
        return self.center(CenterOf.MASS)

    @property
    def is_closed(self) -> bool:
        """Are the start and end points equal?"""
        if self.is_empty:
            raise ValueError("Can't determine if empty Edge or Wire is closed")
        nodes = self._nodes()
        return c1.dist(_start(nodes[0]), _end(nodes[-1])) <= TOLERANCE

    @property
    def is_forward(self) -> bool:
        """Does the Edge/Wire loop forward or reverse"""
        if self.is_empty:
            raise ValueError("Can't determine direction of empty Edge or Wire")
        return getattr(self.wrapped, "fwd", True)

    @property
    def convexity(self) -> Convexity:
        """How the shape this edge was selected from sits around it (see upstream); shape_core's
        topology/_convexity.py answers for every kind (it reads each face's loop sense)"""
        return Shape.convexity.fget(self)

    @property
    def is_interior(self) -> bool:
        """Is this a concave edge of the shape it was selected from?"""
        return self.convexity == Convexity.CONCAVE

    @property
    def length(self) -> float:
        """Edge or Wire length"""
        if self.is_empty:
            return 0.0
        return sum(span_lengths(self._nodes()))

    @property
    def radius(self) -> float:
        """The radius of the (first) edge's circle"""
        if self.is_empty:
            raise ValueError("Shape could not be reduced to a circle")
        crv = self._nodes()[0].crv
        if not isinstance(crv, c1.Circle):
            raise ValueError("Shape could not be reduced to a circle")
        return crv.r

    @property
    def volume(self) -> float:
        """volume - the volume of this Edge or Wire, which is always zero"""
        return 0.0

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        """mass - the mass of this Edge or Wire, which is always zero"""
        del mass_unit, length_unit
        return 0.0

    # ---- Class Methods ----

    @classmethod
    def extrude(cls, obj: Shape, direction: VectorLike):
        """Unused - only here because Mixin1D is a subclass of Shape"""
        return NotImplemented

    # ---- Static Methods ----

    @staticmethod
    def _to_param(edge_wire: Mixin1D, value: float | VectorLike, name: str) -> float:
        """Convert a float or VectorLike into a curve parameter."""
        if isinstance(value, (int, float)):
            return float(value)
        try:
            point = Vector(value)
        except TypeError as exc:
            raise TypeError(f"{name} must be a float or VectorLike, not {value!r}") from exc
        return edge_wire.param_at_point(point)

    # ---- Instance Methods ----

    def __add__(self, other):
        """fuse shape to wire/edge operator +"""
        if other is None:
            summands = []
        else:
            summands = [s for o in ([other] if isinstance(other, Shape) else other) if o is not None
                        for s in (o.get_top_level_shapes() if not o.is_empty else [])]
        if not summands:
            return self
        if not all(s._dim == 1 for s in summands):
            raise ValueError("Only shapes with the same dimension can be added")
        summands = ShapeList([s if isinstance(s, (Edge, Wire)) else
                              (Edge(s.wrapped) if s.wrapped.kind == "edge" else Wire(s.wrapped)) for s in summands])
        summand_edges = [e for summand in summands for e in summand.edges()]
        brought = [s.wrapped for s in summands]
        own_edges = [] if self.is_empty else list(self.edges())
        doubled = any(
            shorter.is_subset_of(longer)
            for index, summand_edge in enumerate(summand_edges)
            for placed in own_edges + summand_edges[:index]
            for shorter, longer in [sorted((summand_edge, placed), key=lambda edge: edge.length)]
        )
        if self.is_empty:
            if len(summands) == 1:
                sum_shape = summands[0]
            else:
                try:
                    if doubled:
                        raise ValueError("Edges lying on one another are fused")
                    sum_shape = _joined_wire(summand_edges, [], brought)
                except (ValueError, RuntimeError):
                    sum_shape = summands.first.fuse(*summands[1:])
                    if sum_shape._history is not None:
                        sum_shape._history.with_inputs([], brought)
        else:
            try:
                if doubled:
                    raise ValueError("Edges lying on one another are fused")
                sum_shape = _joined_wire(own_edges + summand_edges, [self.wrapped], brought)
            except (ValueError, RuntimeError):
                sum_shape = self.fuse(*summands)
        if SkipClean.clean:
            history = sum_shape._history
            sum_shape = sum_shape.clean()
            if sum_shape._history is None and history is not None:
                sum_shape._made_by(history)
        # one edge is returned as the edge, with the record of how it was made
        if len(sum_shape.edges()) == 1:
            sum_shape = sum_shape.edges()[0]._made_by(sum_shape._history)
        return sum_shape

    def __matmul__(self, position: float) -> Vector:
        """Position on wire operator @"""
        return self.position_at(position)

    def __mod__(self, position: float) -> Vector:
        """Tangent on wire operator %"""
        return self.tangent_at(position)

    def __xor__(self, position: float) -> Location:
        """Location on wire caret operator ^"""
        return self.location_at(position)

    def center(self, center_of: CenterOf = CenterOf.GEOMETRY) -> Vector:
        """Center of object"""
        self._needs_geometry("center")
        if center_of == CenterOf.GEOMETRY:
            return self.position_at(0.5)
        if center_of == CenterOf.MASS:
            p = c1.call("curve_centroid", _spans(self._nodes()))
            return Vector(p) if p is not None else self.position_at(0)

        return self.bounding_box().center()

    def common_plane(self, *lines: Edge | Wire | None, tolerance: float = TOLERANCE) -> None | Plane:
        """Find the plane containing all the edges/wires (including self), None if there is none"""
        points: list[Vector] = []
        all_lines: list[Edge | Wire] = [line for line in [self, *lines] if line is not None]
        if any(not isinstance(line, (Edge, Wire)) for line in all_lines):
            raise ValueError("Only Edges or Wires are valid")
        if any(line.is_empty for line in all_lines):
            return None
        result = None
        all_edges: list[Edge] = [e for l in all_lines for e in l.edges()]
        if all(e.geom_type == GeomType.LINE for e in all_edges):
            as_axis = [Axis(e @ 0, e % 0) for e in all_edges]
            if all(a0.is_coaxial(a1) for a0, a1 in combinations(as_axis, 2)):
                origin = as_axis[0].position
                z_dir = Plane(as_axis[0]).x_dir
                result = Plane(origin, z_dir=z_dir)
        if result is None:
            normal_lines = list(filter(lambda line: line.length <= 1e50, all_lines))
            infinite_lines = filter(lambda line: line.length > 1e50, all_lines)
            shortened_lines = [l.trim_to_length(0.5, 10) for l in infinite_lines]
            all_lines = normal_lines + shortened_lines
            # the edges' points read at once (fractions i / 7; a line's two ends are among them)
            edge_lines = [l for l in all_lines if isinstance(l, Edge)]
            rows = c1.call("spans_points_at_fractions", [l._node().span for l in edge_lines],
                           [i / 7 for i in range(8)]) if edge_lines else []
            at = {id(l): [Vector(p) for _, p in row] for l, row in zip(edge_lines, rows)}
            for line in all_lines:
                num_points = 2 if line.geom_type == GeomType.LINE else 8
                if id(line) in at:
                    pts8 = at[id(line)]
                    points.extend([pts8[0], pts8[7]] if num_points == 2 else pts8)
                else:
                    points.extend([line.position_at(i / (num_points - 1)) for i in range(num_points)])
            points = list(set(points))
            extreme_areas = {}
            for subset in combinations(points, 3):
                vector1 = subset[1] - subset[0]
                vector2 = subset[2] - subset[0]
                area = 0.5 * (vector1.cross(vector2).length)
                extreme_areas[area] = subset
            if not extreme_areas:
                return None
            extremes = extreme_areas[sorted(list(extreme_areas.keys()))[-1]]
            x_dir = (extremes[1] - extremes[0]).normalized()
            z_dir = (extremes[2] - extremes[0]).cross(x_dir)
            try:
                c_plane = Plane(origin=(sum(extremes, Vector(0, 0, 0)) / 3), z_dir=z_dir)
            except ValueError:
                result = None
            else:
                common = all(c_plane.contains(p, tolerance) for p in points)
                result = c_plane if common else None
        if result is None:
            return result
        global_center = sum([e.position_at(0.5) for e in all_lines], start=Vector(0, 0, 0)) / len(all_lines)
        center_axis = Axis(global_center, result.z_dir)
        plane_origin = result.intersect(center_axis)
        return result.shift_origin(plane_origin)

    def curvature_comb(self, count: int = 100, max_tooth_size: float | None = None) -> ShapeList[Edge]:
        """Build a curvature comb for a planar (XY) 1D curve (see upstream)"""
        if self.is_empty:
            raise ValueError("Can't create curvature_comb for empty curve")
        pln = self.common_plane()
        if pln is None or not isclose(abs(pln.z_dir.Z), 1.0, abs_tol=TOLERANCE):
            raise ValueError("curvature_comb only works for curves on Plane.XY")
        u_values = np.linspace(0, 1, count, endpoint=not self.is_closed)
        kappas = []
        tangents = []
        for u in u_values:
            tangent = self.derivative_at(u, 1)
            curvature = self.derivative_at(u, 2)
            tangents.append(tangent)
            cross = tangent.cross(curvature)
            kappa = cross.length / (tangent.length**3 + TOLERANCE)
            sign = 1.0 if cross.Z >= 0 else -1.0
            kappas.append(sign * kappa)
        max_kappa_size = max(TOLERANCE, max(abs(k) for k in kappas))
        curve_size = max(self.bounding_box().size)
        max_tooth_size = max_tooth_size if max_tooth_size is not None else curve_size / 10
        scale = max_tooth_size / max_kappa_size
        comb_edges = ShapeList[Edge]()
        for u, kappa, tangent in zip(u_values, kappas, tangents):
            if abs(length := scale * kappa) < TOLERANCE:
                continue
            pnt_on_curve = self @ u
            kappa_dir = tangent.normalized().cross(Vector(0, 0, 1))
            comb_edges.append(Edge.make_line(pnt_on_curve, pnt_on_curve + length * kappa_dir))
        return comb_edges

    def derivative_at(self, position: float | VectorLike, order: int = 2,
                      position_mode: PositionMode = PositionMode.PARAMETER) -> Vector:
        """Derivative along the underlying curve (of the native parameter)"""
        if isinstance(position, (float, int)):
            node, param, closest_forward = self._occt_param_at(position, position_mode)
        else:
            try:
                point_on_curve = Vector(position)
            except Exception as exc:
                raise ValueError("position must be a float or a point") from exc
            if isinstance(self, Wire):
                closest = min(self.edges(), key=lambda e: e.distance_to(point_on_curve))
            else:
                closest = self
            u_value = closest.param_at_point(point_on_curve)
            node, param, closest_forward = closest._occt_param_at(u_value)
        d = node.dn(param, order)[order] if isinstance(node, CurveEdgeNode) else node.crv.dn(param, order)[order]
        if c1.norm(d) == 0:
            return Vector(0, 0, 0)
        derivative = Vector(d)
        if order % 2 == 1:
            if isinstance(self, Wire):
                edge_same_as_wire = closest_forward == self.is_forward
                derivative = derivative if edge_same_as_wire else -derivative
            else:
                derivative = derivative if self.is_forward else -derivative
        return derivative

    def end_point(self) -> Vector:
        """The end point of this edge or wire"""
        self._needs_geometry("end point")
        nodes = self._nodes()
        if isinstance(self, Wire):
            return Vector(_end(nodes[-1]))
        e = nodes[0]
        return Vector(e.crv.d0(e.u1 if self.is_forward else e.u0))

    def start_point(self) -> Vector:
        """The start point of this edge or wire"""
        self._needs_geometry("start point")
        nodes = self._nodes()
        if isinstance(self, Wire):
            return Vector(_start(nodes[0]))
        e = nodes[0]
        return Vector(e.crv.d0(e.u0 if self.is_forward else e.u1))

    # ---- distances ----

    def distance_to_with_closest_points(self, other: Shape | VectorLike) -> tuple[float, Vector, Vector]:
        """Minimal distance and the points: exact for points and curves"""
        if self.is_empty:
            raise ValueError("distance between empty shapes")
        if isinstance(other, Shape) and other.is_empty:
            raise ValueError("distance between empty shapes")
        if not isinstance(other, Shape) or isinstance(other.wrapped, VertexNode):
            p = _v(other) if not isinstance(other, Shape) else other.wrapped.p
            nodes = self._nodes()
            (i, u, d), = c1.call("curve_nearest", _spans(nodes), [p])
            return d, Vector(nodes[i].crv.d0(u)), Vector(p)
        if isinstance(other, Mixin1D):
            d, p, q = c1.call("curve_distance", _spans(self._nodes()), _spans(other._nodes()))
            return d, Vector(p), Vector(q)

        if other._dim is not None and other._dim >= 2:
            d, q, p = other.distance_to_with_closest_points(self)
            return d, p, q
        return super().distance_to_with_closest_points(other)

    # ---- intersections ----

    def intersect(self, *to_intersect, tolerance: float = 1e-6, include_touched: bool = False) -> ShapeList:
        """Find where the shapes meet (upstream's Shape.intersect, for curves)"""
        if not to_intersect or self.is_empty:
            return ShapeList()
        if any(isinstance(obj, Shape) and obj.is_empty for obj in to_intersect):
            return ShapeList()
        for obj in to_intersect:
            if not isinstance(obj, (Shape, Vector, Location, Axis, Plane)):
                raise ValueError(f"Unsupported type for intersect: {type(obj)}")
        common_set = ShapeList([self])
        for other in to_intersect:
            next_set: ShapeList = ShapeList()
            for obj in common_set:
                fn = getattr(obj, "_intersect", None)
                result = fn(other, tolerance, include_touched) if fn is not None else None
                if result:
                    next_set.extend(result.expand() if hasattr(result, "expand") else result)
            if not next_set:
                return ShapeList()
            common_set = ShapeList(dict.fromkeys(next_set))
        return common_set

    def _intersect(self, other, tolerance: float = 1e-6, include_touched: bool = False) -> ShapeList | None:
        """Single-object intersection for Edge/Wire"""
        if isinstance(other, Vector):
            other = Vertex(other)
        elif isinstance(other, Location):
            other = Vertex(other.position)
        elif isinstance(other, Axis):
            other = Edge(other)
        results: ShapeList = ShapeList()
        if isinstance(other, Edge) and other.is_infinite:
            bbox = self.bounding_box(optimal=False)
            other = other.trim_infinite(bbox.diagonal + (other.center() - bbox.center()).length)
        elif isinstance(self, Edge) and self.is_infinite and isinstance(other, (Edge, Wire)):
            # an axis-long edge (Edge(Axis)) meets a curve within the curve's box: the same span of it
            bbox = other.bounding_box(optimal=False)
            trimmed = self.trim_infinite(bbox.diagonal + (self.center() - bbox.center()).length)
            return trimmed._intersect(other, tolerance, include_touched)
        if isinstance(other, Plane):
            results.extend(_curve_plane_section(self, other, tolerance))
        elif isinstance(other, (Edge, Wire)):
            results.extend(_curves_common_and_section(self, other, tolerance))
        elif isinstance(other, Vertex):
            if self.distance_to(other) <= tolerance:
                results.append(other)
        else:
            # faces, shells, solids and compounds answer for the curve (one path: _intersect.intersect)
            result = other._intersect(self, tolerance, include_touched)
            if result:
                results.extend(result)
        return results if results else None

    def __and__(self, other):
        """intersect shape with self operator &"""
        others = other if isinstance(other, (list, tuple)) else [other]
        if self.is_empty or any(isinstance(o, Shape) and o.is_empty for o in others):
            return Shape._zero_of(self, *[o for o in others if isinstance(o, Shape)])
        found = self.intersect(*others)
        if not found:
            return Shape._zero_of(self, *[o for o in others if isinstance(o, Shape)])
        new_shape = found[0] if len(found) == 1 else Shape.make_composite(found)
        self.copy_attributes_to(new_shape, ["wrapped", "_NodeMixin__children"])
        return new_shape

    def split(self, tool, keep: Keep = Keep.TOP):
        """Split by planes, faces or shells (Shape.split: topology/_split.py)"""
        return Shape.split(self, tool, keep)

    def location_at(self, distance: float, position_mode: PositionMode = PositionMode.PARAMETER,
                    frame_method: FrameMethod = FrameMethod.FRENET, x_dir: VectorLike | None = None) -> Location:
        """Location along the curve: z along the tangent, x along the frame's normal (or x_dir)"""
        if frame_method == FrameMethod.CONTINUOUS:
            if isinstance(self, Wire) and x_dir is None:
                return self._continuous_location(distance, position_mode)
            frame_method = FrameMethod.CORRECTED
        if isinstance(self, Wire):
            if frame_method == FrameMethod.CORRECTED:
                if position_mode == PositionMode.PARAMETER:
                    param = self.param_at(distance)
                else:
                    param = self.param_at(distance / self.length)
                adaptor = self.geom_adaptor()
                return self._frame_location_comp(adaptor, param, x_dir)
            if position_mode == PositionMode.PARAMETER:
                node, param, _ = self._occt_param_at(distance * self.length, PositionMode.LENGTH)
            else:
                node, param, _ = self._occt_param_at(distance, PositionMode.LENGTH)
        else:
            if position_mode == PositionMode.PARAMETER:
                param = self.param_at(distance)
            else:
                param = self.param_at(distance / self.length)
            node = self._node()
        kind = "frenet" if frame_method == FrameMethod.FRENET else "corrected"
        (p, t, nrm), = c1.call("curve_frames", node.span, [param], kind).tolist()
        return self._frame_location(tuple(p), tuple(t), tuple(nrm), x_dir)

    def _frame_location(self, pnt, tangent, normal, x_dir) -> Location:
        if x_dir is not None:
            xd = _v(x_dir)
            if c1.norm(c1.cross(xd, tangent)) <= 1e-12 * max(1.0, c1.norm(xd)):
                raise ValueError(
                    f"Unable to create location with given x_dir {x_dir}. "
                    f"x_dir must be perpendicular to shape's tangent {tuple(Vector(tangent))}."
                )
            x = xd
        else:
            x = normal
        # (+ 0.0 clears negative zeros, which tip Euler angles at gimbal lock the other way)
        x = tuple(c + 0.0 for c in x)
        tangent = tuple(c + 0.0 for c in tangent)
        loc = Location(Plane(origin=pnt, x_dir=x, z_dir=tangent))
        if self.is_forward:
            return loc
        return -loc

    def _frame_location_comp(self, adaptor: WireAdaptor, param: float, x_dir) -> Location:
        """The corrected frame on the wire's composite curve at a composite parameter"""
        p, t, nrm = c1.call("wire_frame", _spans(adaptor._nodes), param)
        # the comp curve runs as the wire's edges do; the location follows the upstream sign rules
        if not self.is_forward:
            t = (-t[0], -t[1], -t[2])
        return self._frame_location(tuple(p), tuple(t), tuple(nrm), x_dir)

    def locations(self, distances: Iterable[float] | None = None,
                  position_mode: PositionMode = PositionMode.PARAMETER,
                  frame_method: FrameMethod = FrameMethod.FRENET, x_dir: VectorLike | None = None,
                  deflection: float | None = None) -> list[Location]:
        """Locations along curve, at the distances or wherever the deflection needs one"""
        if deflection is not None:
            out = []
            wnodes = self._nodes() if isinstance(self, Wire) else None
            pts = self._deflection_points(deflection)
            if frame_method != FrameMethod.FRENET and wnodes is not None:
                # the corrected frame runs along the wire's composite curve
                adaptor = WireAdaptor(wnodes)
                index = {id(n): k for k, n in enumerate(wnodes)}
                return [self._frame_location_comp(adaptor, adaptor.param_of(index[id(e)], u), x_dir) for e, u in pts]
            kind = "frenet" if frame_method == FrameMethod.FRENET else "corrected"
            for e, group in groupby(pts, key=lambda q: id(q[0])):
                group = list(group)
                node = group[0][0]
                frames = c1.call("curve_frames", (node.crv.h, node.u0, node.u1, True), [u for _, u in group], kind)
                for p, t, nrm in frames.tolist():
                    if isinstance(self, Wire) and not node.fwd:
                        t = (-t[0], -t[1], -t[2])
                    out.append(self._frame_location(tuple(p), tuple(t), tuple(nrm), x_dir))
            return out
        if distances is not None:
            return [self.location_at(d, position_mode, frame_method, x_dir) for d in distances]
        raise ValueError("Either distances or deflection must be provided")

    def normal(self) -> Vector:
        """The normal of a planar curve"""
        if self.is_empty:
            raise ValueError("Can't find normal of empty edge/wire")
        gtype = self.geom_type
        if gtype in (GeomType.CIRCLE, GeomType.ELLIPSE):
            return Vector(self._nodes()[0].crv.z)
        return Vector(c1.call("curve_normal", _spans(self._nodes())))

    def offset_2d(self, distance: float, kind: Kind = Kind.ARC, side: Side = Side.BOTH, closed: bool = True,
                  plane: Plane | None = None, as_bspline: bool = True) -> Edge | Wire:
        """Offset a planar edge/wire within its plane (see upstream)"""
        line = self if isinstance(self, Wire) else Wire([self])
        line_edges = line.edges()
        start = line.position_at(0)
        tangent = line.tangent_at(0)
        start_axis = Axis(start, tangent)
        is_straight = all(
            edge.geom_type == GeomType.LINE and Axis(edge @ 0, edge % 0).is_coaxial(start_axis)
            for edge in line_edges
        )
        references = [self.location.z_axis.direction, line_edges[0].location.z_axis.direction, Vector(0, 0, 1)]
        normal: Vector | None = None
        if plane is not None:
            normal = plane.z_dir
        elif is_straight:
            for reference in references:
                if abs(reference.dot(tangent)) < TOLERANCE:
                    normal = reference
                    break
        else:
            own_plane = line.common_plane()
            if own_plane is not None:
                normal = own_plane.z_dir
                for reference in references:
                    if abs(normal.dot(reference)) > 1 - TOLERANCE:
                        normal = reference
                        break
        signed_distance = distance
        if side != Side.BOTH and line.is_closed and normal is not None:
            steps = max(16, 8 * len(line_edges))
            points = [line.position_at(i / steps) for i in range(steps)]
            twice_area = sum(
                (points[i] - points[0]).cross(points[i + 1] - points[0]).dot(normal) for i in range(1, steps - 1)
            )
            left_is_outside = twice_area < 0
            outwards = left_is_outside == (side == Side.LEFT)
            signed_distance = abs(distance) if outwards else -abs(distance)
        # a straight line is offset on the plane of this normal (upstream's spine face); anything else on
        # the plane the kernel finds for the wire
        spine_normal = normal if is_straight else None
        if normal is None:
            if is_straight:
                # a perpendicular to the line (its Frenet frame's conventional normal)
                (_, _, nrm), = c1.call("curve_frames", line_edges[0]._node().span, [line_edges[0]._node().u0],
                                       "frenet").tolist()
                normal = Vector(nrm)

            else:
                raise RuntimeError(f"2D offset failed with distance {distance}")
        offset_wire = _offset_wire(line, signed_distance, kind, normal, side == Side.BOTH and not line.is_closed)
        if offset_wire is None:
            raise RuntimeError(f"2D offset failed with distance {distance}")
        offset_wire = _on_offset_plane(offset_wire, line, spine_normal, as_bspline)
        if side != Side.BOTH and not line.is_closed:
            endpoints = (line.position_at(0), line.position_at(1))
            offset_edges = offset_wire.edges().filter_by(
                lambda e: (e.geom_type == GeomType.CIRCLE and any((e.arc_center - pt).length < TOLERANCE
                                                                   for pt in endpoints)),
                reverse=True,
            )
            wires = edges_to_wires(offset_edges)
            to_the_left = normal.cross(tangent)
            on_side = []
            for wire in wires:
                beside_start = min((wire.position_at(0), wire.position_at(1)), key=lambda end: (end - start).length)
                is_left = (beside_start - start).dot(to_the_left) > 0
                if is_left == (side == Side.LEFT):
                    on_side.append(wire)
            if not on_side:
                raise ValueError(
                    f"Nothing is left of an offset of {distance} on the {side.name} side - reduce the "
                    "distance or use the other side"
                )
            offset_wire = on_side[0]
            if closed:
                self0 = line.position_at(0)
                self1 = line.position_at(1)
                end0 = offset_wire.position_at(0)
                end1 = offset_wire.position_at(1)
                if (self0 - end0).length - abs(distance) <= TOLERANCE:
                    edge0 = Edge.make_line(self0, end0)
                    edge1 = Edge.make_line(self1, end1)
                else:
                    edge0 = Edge.make_line(self0, end1)
                    edge1 = Edge.make_line(self1, end0)
                offset_wire = Wire(line.edges() + offset_wire.edges() + ShapeList([edge0, edge1]))
        offset_edges = offset_wire.edges()
        return offset_edges[0] if len(offset_edges) == 1 else offset_wire

    def perpendicular_line(self, length: float, u_value: float, plane: Plane = Plane.XY) -> Edge:
        """A line on the plane perpendicular to and centered on self at u_value"""
        start = self.position_at(u_value)
        local_plane = Plane(origin=start, x_dir=self.tangent_at(u_value), z_dir=plane.z_dir)
        return Edge.make_line(start + local_plane.y_dir * length / 2, start - local_plane.y_dir * length / 2)

    def position_at(self, position: float, position_mode: PositionMode = PositionMode.PARAMETER) -> Vector:
        """Position along the 1D shape"""
        if isinstance(self, Edge) and position_mode == PositionMode.PARAMETER:
            return Vector(self._node().point_at(float(position)))
        if isinstance(self, Wire):
            edge, fraction = self._edge_at(position, position_mode)
            return Vector(edge._node().point_at(float(fraction)))
        node, param, _ = self._occt_param_at(position, position_mode)
        return Vector(node.crv.d0(param))

    def positions(self, distances: Iterable[float] | None = None,
                  position_mode: PositionMode = PositionMode.PARAMETER,
                  deflection: float | None = None) -> list[Vector]:
        """Positions along the curve, at the distances or wherever the deflection needs one"""
        if deflection is not None:
            return [Vector(e.crv.d0(u)) for e, u in self._deflection_points(deflection)]
        if distances is not None:
            return [self.position_at(d, position_mode) for d in distances]
        raise ValueError("Either distances or deflection must be provided")

    def _deflection_points(self, deflection: float) -> list:
        if isinstance(self, Wire):
            nodes = self._nodes()
            quasi = len(nodes) > 1 or nodes[0].crv.continuity() < 2
        else:
            nodes = [self._node().oriented(True)]
            quasi = nodes[0].crv.continuity() < 2
        pts = _deflection_discretizer(nodes, deflection, quasi)
        if not pts:
            raise RuntimeError("Deflection calculation failed")
        return pts

    @deprecated("project is deprecated; use project_to_shape instead.")
    def project(self, face, direction: VectorLike, closest: bool = True):
        """Project onto a face along the specified direction (deprecated)"""
        if self.is_empty or not face:
            raise ValueError("Can't project an empty Edge or Wire onto empty Face")
        wires = Wire(self.edges()).project_to_shape(face, direction) if isinstance(self, Edge) else \
            self.project_to_shape(face, direction)
        if closest:
            return min(wires, key=lambda w: self.distance_to(w))
        return wires

    def drawing_view(self, viewpoint: VectorLike, up: VectorLike = (0, 0, 1), look_at: VectorLike | None = None,
                     focus: float | None = None) -> DrawingViewOutput:
        """The line drawing of this shape as seen from a viewpoint: its edges, split into visible and
        hidden by the active kernel's hidden-line removal, in the view's coordinates (see upstream)"""
        if self.is_empty:
            raise ValueError("Can't project empty edge/wire")
        if focus:
            raise kb_.unsupported("a perspective drawing_view (focus)", "use an orthographic view")
        visible, hidden = _drawing_view_edges(self, viewpoint, up, look_at)
        visible = [e.to_analytic() for e in visible]
        hidden = [e.to_analytic() for e in hidden]
        visible = _merge_edges(_drop_subset_edges(visible, None, TOLERANCE), TOLERANCE)
        hidden = _drop_subset_edges(hidden, visible, TOLERANCE)
        hidden = _merge_edges(hidden, TOLERANCE)

        return DrawingViewOutput(ShapeList(visible), ShapeList(hidden))

    @deprecated("project_to_viewport is deprecated; use drawing_view instead.")
    def project_to_viewport(self, viewport_origin: VectorLike, viewport_up: VectorLike = (0, 0, 1),
                            look_at: VectorLike | None = None, focus: float | None = None) -> DrawingViewOutput:
        """project_to_viewport (deprecated)"""
        return self.drawing_view(viewport_origin, viewport_up, look_at, focus)

    def tangent_angle_at(self, location_param: float = 0.5, position_mode: PositionMode = PositionMode.PARAMETER,
                         plane: Plane = Plane.XY) -> float:
        """The tangent angle (degrees, 0..360) at the location"""
        tan_vector = self.tangent_at(location_param, position_mode)
        return (plane.x_dir.get_signed_angle(tan_vector, plane.z_dir) + 360) % 360.0

    def tangent_at(self, position: float | VectorLike = 0.5,
                   position_mode: PositionMode = PositionMode.PARAMETER) -> Vector:
        """Tangent at a parameter, length or point on the shape"""
        return self.derivative_at(position, 1, position_mode).normalized()

    def to_splines(self, degree: int = 3, tolerance: float = 1e-3, nurbs: bool = False) -> Self:
        """The edges as B-splines: lines, conics and B-splines exactly (rational where needed and
        nurbs is set), other curves approximated within tolerance"""
        if self.is_empty:
            raise ValueError("Cannot approximate an empty shape")
        out = []
        for e in self._nodes():
            crv = e.crv
            if isinstance(crv, c1.BSpline) and not crv.periodic:
                bs = crv.segment(e.u0, e.u1) if (e.u0, e.u1) != (crv.first(), crv.last()) else crv
                bs = bs.unperiodic()
            elif isinstance(crv, (c1.Line, c1.Circle, c1.Ellipse, c1.Parabola, c1.Hyperbola)) and (
                    nurbs or isinstance(crv, (c1.Line, c1.Parabola))):
                bs = crv.to_bspline(e.u0, e.u1)
            elif isinstance(crv, c1.BSpline):
                bs = crv.segment(e.u0, e.u1)
            else:
                bs = ops.approximate_curve(crv, e.u0, e.u1, tolerance)
            ws = bs.weights
            rational = ws is not None and any(abs(w - ws[0]) > 1e-12 * max(1.0, abs(ws[0])) for w in ws)
            if degree >= 3 and (bs.p > degree or (rational and not nurbs)):
                # OCCT's BSplineRestriction: the degree limited (cubic), weights dropped unless nurbs
                bs = ops.approximate_curve(bs, bs.first(), bs.last(), tolerance)
            out.append(CurveEdgeNode(bs, bs.first(), bs.last(), e.fwd))
        if isinstance(self, Edge):
            return self._placed(out[0])
        return self._placed(OrientedWireNode(out if self.is_forward else
                                             [_reversed_node(n) for n in reversed(out)], self.is_forward))

def _piece_edge(pc) -> Edge | None:
    """An edge on XY from one curve of ICadKernel.hidden_lines (exact=False: a drawing segment as a piece);
    None only for a segment of no length (its two ends one point). A curve that cannot be made is raised,
    never dropped from the drawing."""
    kind, v = pc
    if kind == "line":
        if math.hypot(v[3] - v[0], v[4] - v[1]) <= TOLERANCE:
            return None
        return Edge.make_line((v[0], v[1], 0.0), (v[3], v[4], 0.0))
    if kind == "arc":
        return Edge(CurveEdgeNode(*c1.from_piece(pc)))
    if kind == "nurbs":
        n = int(v[1])
        pts = [(v[2 + 4 * i], v[3 + 4 * i], 0.0) for i in range(n)]
        ws = [v[5 + 4 * i] for i in range(n)]
        if any(abs(w - 1.0) > 1e-15 for w in ws):
            return Edge.make_bezier(*pts, weights=ws)
        return Edge.make_bezier(*pts)
    raise ValueError(f"hidden_lines: a drawing curve of unknown kind {kind!r}")


def _drawing_view_edges(shape: Shape, viewpoint, up, look_at) -> tuple[list, list]:
    """(visible, hidden) edges of the shape seen from viewpoint, in the view frame (x right, y up)"""
    eye = Vector(viewpoint)
    look = Vector(look_at) if look_at else shape.center()
    projection_dir = (eye - look).normalized()
    upv = Vector(up).normalized()
    zv = projection_dir
    yv = (upv - zv * upv.dot(zv)).normalized()
    xv = yv.cross(zv)

    bodies = []
    loose = []
    for leaf in _leaves(shape.wrapped):
        if leaf.kind in ("solid", "shell"):
            bodies.append(leaf.body)
        elif leaf.kind == "face":
            bodies.append(kb_.face_sheet(leaf))
        elif leaf.kind in ("edge", "wire"):
            loose.append(leaf)
    visible, hidden = [], []
    if bodies:
        try:
            drawing = kb_.NK().hidden_lines([b._shape for b in bodies], tuple(-zv), tuple(upv),
                                            None, False, TOLERANCE)

        except kb_.KernelError as e:
            raise kb_.refused("drawing_view", e) from None
        for pc, seen in zip(drawing["curves"], drawing["visible"].tolist()):
            e = _piece_edge(pc)
            if e is None or e.length <= TOLERANCE:
                continue
            (visible if seen else hidden).append(e)
    if loose:
        # an orthographic projection onto the view plane is linear: curves map exactly
        o = eye
        m = [[xv.X, xv.Y, xv.Z, -xv.dot(o)], [yv.X, yv.Y, yv.Z, -yv.dot(o)], [0.0, 0.0, 0.0, 0.0]]
        for leaf in loose:
            nodes = [_edge_node(leaf)] if leaf.kind == "edge" else [_edge_node(n) for n in leaf.edges]
            for n in nodes:
                # an edge seen end on (every point onto one) projects to a point: no edge; any other
                # failure of the projection is raised
                e3 = Edge(n)
                pts = [e3.position_at(t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
                xy = [(xv.dot(p - o), yv.dot(p - o)) for p in pts]
                if max(math.hypot(x - xy[0][0], y - xy[0][1]) for x, y in xy) <= TOLERANCE:
                    continue
                crv, a, b = n.crv.transformed_span(m, n.u0, n.u1)
                e = Edge(CurveEdgeNode(crv, a, b))
                if e.length > TOLERANCE:
                    visible.append(e)

    return visible, hidden


def _curve_plane_section(shape: Mixin1D, plane: Plane, tol: float) -> list:
    nodes = shape._nodes()
    items = c1.call("curve_plane_section", _spans(nodes), _v(plane.origin), _v(plane.z_dir), tol)
    return [Edge(nodes[i]) if i >= 0 else Vertex(*p) for i, p in items]


def _curves_common_and_section(self: Mixin1D, other: Mixin1D, tol: float) -> list:
    """The stretches of self lying on other, and the points where they cross or touch"""
    out: list = []
    a_nodes = self._nodes()
    overlaps, pts = c1.call("curve_common", _spans(a_nodes), _spans(other._nodes()), tol)
    common_edges = [CurveEdgeNode(a_nodes[i].crv, lo, hi, a_nodes[i].fwd) for i, lo, hi in overlaps]
    if common_edges:
        if len(common_edges) > 1 and isinstance(self, Wire):
            out.extend(Wire.combine([Edge(e) for e in common_edges]))
        else:
            out.extend(Edge(e) for e in common_edges)
    out.extend(Vertex(*p) for p in pts)
    return out


# ----------------------------------------------------------------------------- 2D offset

def _offset_wire(line: Wire, distance: float, kind: Kind, normal: Vector, both_sides: bool) -> Wire:
    """The 2D offset of a planar wire in the plane normal to `normal` (ICadKernel offset_wire_2d): a closed
    wire outward by distance (negative: inward), an open one the closed contour around it; corners rounded
    (Kind.ARC) or mitred (Kind.INTERSECTION). A refusal is the kernel's error."""
    del both_sides  # an open wire's offset is always the contour around it
    try:
        pieces = c1.call("offset_wire_2d", _spans(line._nodes()), tuple(normal), float(distance), kind != Kind.INTERSECTION)
    except KernelError as e:
        raise RuntimeError(f"2D offset failed with distance {distance}: {e}") from None
    return Wire([Edge(n) for n in as_curve_nodes([EdgeNode(p) for p in pieces])])


def _on_offset_plane(offset_wire: Wire, line: Wire, spine_normal: Vector | None, as_bspline: bool) -> Wire:
    """The offset's edges marked with the plane they were made on (``CurveEdgeNode.pln``), as upstream's
    offset edges keep curves on the plane of the face BRepOffsetAPI_MakeOffset worked on: the plane of
    spine_normal for a straight line, else the face upstream makes on the wire, whose plane is the one the
    wire's edges share or else the kernel's least-squares plane through them (ICadKernel plane_fit_normal,
    upstream's BRepLib_FindSurface, facing so that a closed wire runs round it anticlockwise). Upstream
    offsets a lone edge as its two halves. The B-splines replacing offset curves are new edges, made on no
    plane (with as_bspline, those are the edges that are neither lines nor circles)."""
    if spine_normal is not None:
        normal = tuple(spine_normal)
    else:
        edges = line.edges()
        if len(edges) == 1:
            nodes = [edges[0].trim(0.0, 0.5)._node(), edges[0].trim(0.5, 1.0)._node()]
        else:
            nodes = line._nodes()
        normal = shared_plane(nodes)
        if normal is None:
            normal = tuple(c1.call("plane_fit_normal", _spans(nodes), line.is_closed))
    for node in offset_wire.wrapped.edges:
        if not as_bspline or _geom_type_of(node.crv) in (GeomType.LINE, GeomType.CIRCLE):
            node.pln = normal
    return offset_wire


# ----------------------------------------------------------------------------- Edge

class Edge(Mixin1D):
    """An Edge: a curve segment with an orientation"""

    build123d_type = "Edge"
    order = 1.0

    def __init__(self, obj: Any = None, label: str = "", color: Color | None = None, parent=None):
        if isinstance(obj, Axis):
            obj = CurveEdgeNode(c1.Line(_v(obj.position), _v(obj.direction)), -INFINITE, INFINITE)
        elif isinstance(obj, Shape):
            obj = obj.wrapped
        if isinstance(obj, WireNode) and len(obj.edges) == 1:
            e = _edge_node(obj.edges[0])
            obj = e if wire_fwd(obj) else _reversed_node(e)
        if isinstance(obj, CompoundNode):
            leaves = _leaves(obj)
            if len(leaves) == 1 and leaves[0].kind == "edge":
                obj = leaves[0]
        if isinstance(obj, EdgeNode) and not isinstance(obj, CurveEdgeNode):
            obj = as_curve_node(obj)
        super().__init__(obj, label, color, parent)

    def _node(self) -> CurveEdgeNode:
        if self.is_empty:
            raise ValueError("Can't find the curve of an empty edge")
        w = self.wrapped
        if not isinstance(w, CurveEdgeNode):
            w = as_curve_node(w)
        return w

    def _node_position(self, u: float):
        return tuple(self.position_at(u))

    @property
    def geom_type(self) -> GeomType:
        if self.is_empty:
            return GeomType.OTHER
        return _geom_type_of(self._node().crv)

    # ---- Properties ----

    @property
    def arc_center(self) -> Vector:
        """center of an underlying circle or ellipse geometry."""
        geom_type = self.geom_type
        if geom_type in (GeomType.CIRCLE, GeomType.ELLIPSE):
            return Vector(self._node().crv.o)
        raise ValueError(f"{geom_type} has no arc center")

    def edges(self, select: Select = Select.ALL) -> ShapeList[Edge]:
        return self._select(ShapeList([self]) if not self.is_empty else ShapeList(), select)

    def edge(self) -> Edge:
        return self

    def vertices(self, select: Select = Select.ALL) -> ShapeList[Vertex]:
        if self.is_empty:
            return ShapeList()
        e = self._node()
        a, b = e.ends()

        pts = [a] if c1.dist(a, b) <= TOLERANCE else [a, b]
        out = []
        for p in pts:
            v = Vertex(*p)
            v._extracted_from(self)
            out.append(v)
        return self._select(ShapeList(_mark_vertices(self.wrapped, out)), select)  # parity-d: corner identity

    # ---- Class Methods ----

    @classmethod
    def _of(cls, crv, u0, u1, fwd=True) -> Edge:
        return cls(CurveEdgeNode(crv, u0, u1, fwd))

    @classmethod
    def extrude(cls, obj: Vertex, direction: VectorLike) -> Edge:
        """Extrude a Vertex into an Edge"""
        if not obj:
            raise ValueError("Can't extrude empty vertex")
        p = Vector(obj)
        return cls.make_line(p, p + Vector(direction))

    @classmethod
    def make_bezier(cls, *cntl_pnts: VectorLike, weights: list[float] | None = None) -> Edge:
        """A rational (with weights) or non-rational bezier curve"""
        if len(cntl_pnts) < 2:
            raise ValueError("At least two control points must be provided (start, end)")
        if len(cntl_pnts) > 25:
            raise ValueError("The maximum number of control points is 25")
        if weights:
            if len(cntl_pnts) != len(weights):
                raise ValueError("A weight must be provided for each control point")
        crv = c1.Bezier([_v(p) for p in cntl_pnts], [float(w) for w in weights] if weights else None)
        return cls._of(crv, 0.0, 1.0)

    @classmethod
    def make_circle(cls, radius: float, plane: Plane = Plane.XY, start_angle: float = 360.0, end_angle: float = 360,
                    angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE) -> Edge:
        """A circle centered on the origin of plane, or an arc of it"""
        circ = c1.Circle(_v(plane.origin), _v(plane.z_dir), _v(plane.x_dir), radius)
        if start_angle == end_angle:
            return cls._of(circ, 0.0, c1.TWO_PI)
        ccw = angular_direction == AngularDirection.COUNTER_CLOCKWISE
        if ccw:
            start, end = radians(start_angle), radians(end_angle)
        else:
            start, end = radians(end_angle), radians(start_angle)
        return cls._of(*_arc_of_conic(circ, start, end, ccw))

    @classmethod
    def make_constrained_arcs(cls, *args, sagitta: Sagitta = Sagitta.SHORT, **kwargs) -> ShapeList[Edge]:
        """Planar circular arcs on XY tangent to / through / centred by the constraints (see upstream)"""
        from .constrained_lines import (
            _make_2tan_on_arcs,
            _make_2tan_rad_arcs,
            _make_3tan_arcs,
            _make_tan_cen_arcs,
            _make_tan_on_rad_arcs,
        )

        tangency_one = args[0] if len(args) > 0 else None
        tangency_two = args[1] if len(args) > 1 else None
        tangency_three = args[2] if len(args) > 2 else None
        tangency_one = kwargs.pop("tangency_one", tangency_one)
        tangency_two = kwargs.pop("tangency_two", tangency_two)
        tangency_three = kwargs.pop("tangency_three", tangency_three)
        radius = kwargs.pop("radius", None)
        center = kwargs.pop("center", None)
        center_on = kwargs.pop("center_on", None)
        if kwargs:
            raise TypeError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")
        tangency_args = [t for t in (tangency_one, tangency_two, tangency_three) if t is not None]
        tangencies: list = []
        for tangency_arg in tangency_args:
            if isinstance(tangency_arg, Axis):
                tangencies.append(Edge(tangency_arg))
                continue
            if isinstance(tangency_arg, Edge):
                tangencies.append(tangency_arg)
                continue
            if isinstance(tangency_arg, tuple):
                if isinstance(tangency_arg[0], Axis):
                    tangencies.append((Edge(tangency_arg[0]), tangency_arg[1]))
                    continue
                if isinstance(tangency_arg[0], Edge):
                    tangencies.append(tangency_arg)
                    continue
            if isinstance(tangency_arg, Vertex):
                tangencies.append(Vector(tangency_arg) + tangency_arg.position)
                continue
            try:
                tangencies.append(Vector(tangency_arg))
            except Exception as exc:
                raise TypeError(f"Invalid tangency: {tangency_arg!r}") from exc
        order = sorted(range(len(tangencies)), key=lambda i: isinstance(tangencies[i], Vector))
        tangencies = [tangencies[i] for i in order]
        arc_ends = (order.index(0), order.index(1)) if len(order) > 1 else (0, 1)
        tan_count = len(tangencies)
        if not 1 <= tan_count <= 3:
            raise TypeError("Provide 1 to 3 tangency targets.")
        if radius is not None and radius <= 0:
            raise ValueError("radius must be > 0.0")
        if center_on is not None and isinstance(center_on, Axis):
            center_on = Edge(center_on)
        if tan_count == 2 and radius is not None and center is None and center_on is None:
            return _make_2tan_rad_arcs(*tangencies, radius=radius, sagitta=sagitta, arc_ends=arc_ends,
                                       edge_factory=cls)
        if tan_count == 2 and center_on is not None and radius is None and center is None:
            return _make_2tan_on_arcs(*tangencies, center_on=center_on, sagitta=sagitta, arc_ends=arc_ends,
                                      edge_factory=cls)
        if tan_count == 3 and radius is None and center is None and center_on is None:
            return _make_3tan_arcs(*tangencies, sagitta=sagitta, arc_ends=arc_ends, edge_factory=cls)
        if tan_count == 1 and center is not None and radius is None and center_on is None:
            return _make_tan_cen_arcs(*tangencies, center=center, edge_factory=cls)
        if tan_count == 1 and center_on is not None and radius is not None:
            return _make_tan_on_rad_arcs(*tangencies, center_on=center_on, radius=radius, edge_factory=cls)
        raise ValueError("Unsupported or ambiguous combination of constraints.")

    @classmethod
    def make_constrained_lines(cls, *args, **kwargs) -> ShapeList[Edge]:
        """Planar lines on XY tangent to curves, through a point or at an orientation (see upstream)"""
        from .constrained_lines import _make_2tan_lines, _make_tan_oriented_lines

        tangency_one = args[0] if len(args) > 0 else None
        tangency_two = args[1] if len(args) > 1 else None
        tangency_one = kwargs.pop("tangency_one", tangency_one)
        tangency_two = kwargs.pop("tangency_two", tangency_two)
        angle = kwargs.pop("angle", None)
        direction = kwargs.pop("direction", None)
        direction = Vector(direction) if direction is not None else None
        is_ref = angle is not None or direction is not None
        if kwargs:
            raise TypeError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")
        tangency_args = [t for t in (tangency_one, tangency_two) if t is not None]
        if len(tangency_args) != 2:
            raise TypeError("Provide exactly 2 tangency targets.")
        tangencies: list = []
        for i, tangency_arg in enumerate(tangency_args):
            if isinstance(tangency_arg, Axis):
                if i == 1 and is_ref:
                    tangencies.append(tangency_arg)
                else:
                    tangencies.append(Edge(tangency_arg))
                continue
            if isinstance(tangency_arg, Edge):
                tangencies.append(tangency_arg)
                continue
            if isinstance(tangency_arg, tuple) and isinstance(tangency_arg[0], Edge):
                tangencies.append(tangency_arg)
                continue
            try:
                tangencies.append(Vector(tangency_arg))
            except Exception as exc:
                raise TypeError(f"Invalid tangency: {tangency_arg!r}") from exc
        tangencies = sorted(tangencies, key=lambda x: isinstance(x, (Axis, Vector)))
        if angle is not None or direction is not None:
            if isinstance(tangencies[0], tuple):
                assert isinstance(tangencies[0][0], Edge), "Internal error - 1st tangency must be Edge"
            else:
                assert isinstance(tangencies[0], Edge), "Internal error - 1st tangency must be Edge"
            if angle is not None:
                ang_rad = radians(angle)
            else:
                ang_rad = atan2(direction.Y, direction.X)
            assert isinstance(tangencies[1], Axis), "Internal error - 2nd tangency must be an Axis"
            return _make_tan_oriented_lines(tangencies[0], tangencies[1], ang_rad, edge_factory=cls)
        assert not isinstance(tangencies[0], (Axis, Vector)), "Internal error - 1st tangency can't be an Axis | Vector"
        assert not isinstance(tangencies[1], Axis), "Internal error - 2nd tangency can't be an Axis"
        return _make_2tan_lines(tangencies[0], tangencies[1], edge_factory=cls)

    @classmethod
    def make_ellipse(cls, x_radius: float, y_radius: float, plane: Plane = Plane.XY, start_angle: float = 360.0,
                     end_angle: float = 360.0,
                     angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE) -> Edge:
        """An ellipse centered at the origin of plane, or an arc of it"""
        o, z = _v(plane.origin), _v(plane.z_dir)
        if y_radius > x_radius:
            correction_angle = 90.0 * DEG2RAD
            ell = c1.Ellipse(o, z, _v(plane.y_dir), y_radius, x_radius)
        else:
            correction_angle = 0.0
            ell = c1.Ellipse(o, z, _v(plane.x_dir), x_radius, y_radius)
        if start_angle == end_angle:
            return cls._of(ell, 0.0, c1.TWO_PI)
        a1 = (start_angle * DEG2RAD) - correction_angle
        a2 = (end_angle * DEG2RAD) - correction_angle
        if angular_direction == AngularDirection.COUNTER_CLOCKWISE:
            if a2 <= a1:
                a2 += 2 * pi
            sense = True
            alpha1, alpha2 = a1, a2
        else:
            if a2 >= a1:
                a2 -= 2 * pi
            sense = False
            alpha1, alpha2 = a2, a1
        return cls._of(*_arc_of_conic(ell, alpha1, alpha2, sense))

    @classmethod
    def make_parabola(cls, focal_length: float, plane: Plane = Plane.XY, start_angle: float = 0.0,
                      end_angle: float = 90.0,
                      angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE) -> Edge:
        """A parabola with its vertex at the origin of plane (parameters given as 'angles', as upstream)"""
        par = c1.Parabola(_v(plane.origin), _v(plane.z_dir), _v(plane.x_dir), focal_length)
        return cls._of(*_arc_of_open(par, start_angle * DEG2RAD, end_angle * DEG2RAD,
                                     angular_direction == AngularDirection.COUNTER_CLOCKWISE))

    @classmethod
    def make_hyperbola(cls, x_radius: float, y_radius: float, plane: Plane = Plane.XY, start_angle: float = 360.0,
                       end_angle: float = 360.0,
                       angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE) -> Edge:
        """A hyperbola centered at the origin of plane"""
        o, z = _v(plane.origin), _v(plane.z_dir)
        if y_radius > x_radius:
            correction_angle = 90.0 * DEG2RAD
            hyp = c1.Hyperbola(o, z, _v(plane.y_dir), y_radius, x_radius)
        else:
            correction_angle = 0.0
            hyp = c1.Hyperbola(o, z, _v(plane.x_dir), x_radius, y_radius)
        if start_angle == end_angle:
            return cls._of(hyp, -INFINITE, INFINITE)
        return cls._of(*_arc_of_open(hyp, start_angle * DEG2RAD - correction_angle,
                                     end_angle * DEG2RAD - correction_angle,
                                     angular_direction == AngularDirection.COUNTER_CLOCKWISE))

    @classmethod
    def make_helix(cls, pitch: float, height: float, radius: float, center: VectorLike = (0, 0, 0),
                   normal: VectorLike = (0, 0, 1), angle: float = 0.0, lefthand: bool = False):
        """A helix on a cylinder (angle 0) or a cone (apex angle in degrees)"""
        line_sign = -1 if lefthand else 1
        line_dir = Vector(line_sign * 2 * pi, pitch).normalized()
        line_len = (height / line_dir.Y) / cos(radians(angle))
        # the frame's x: the kernel's conventional perpendicular of the axis
        hel = c1.Helix(_v(center), _v(normal), (0.0, 0.0, 0.0), radius, angle * DEG2RAD, line_dir.X, line_dir.Y,
                       line_len)

        return cls._of(hel, 0.0, line_len)

    @classmethod
    def make_line(cls, point1: VectorLike, point2: VectorLike) -> Edge:
        """A line between two points"""
        a, b = _v(point1), _v(point2)
        ln = c1.dist(a, b)
        if ln <= TOLERANCE * 1e-3:
            raise ValueError("Cannot make a line of zero length")
        return cls._of(c1.Line(a, c1.sub(b, a)), 0.0, ln)

    @classmethod
    def make_mid_way(cls, first: Edge, second: Edge, middle: float = 0.5) -> Edge:
        """A line between two edges"""
        first_run = first.position_at(1) - first.position_at(0)
        second_run = second.position_at(1) - second.position_at(0)
        flip = first_run.dot(second_run) < 0
        pnts = [
            Edge.make_line(first.position_at(i), second.position_at(1 - i if flip else i)).position_at(middle)
            for i in [0, 1]
        ]
        return Edge.make_line(*pnts)

    @classmethod
    def make_spline(cls, points: list[VectorLike], tangents: list[VectorLike] | None = None, periodic: bool = False,
                    parameters: list[float] | None = None, scale: bool = True, tol: float = 1e-6) -> Edge:
        """Interpolate a spline through the points (upstream's algorithm: chord length parameters,
        cubic with end tangents from the neighbouring points unless given)"""
        point_vectors = [Vector(point) for point in points]
        tangent_vectors = tuple(Vector(v) if v is not None else None for v in tangents) if tangents else None
        if parameters is not None and len(parameters) != (len(point_vectors) + periodic):
            raise ValueError(
                "There must be one parameter for each interpolation point "
                "(plus one if periodic), or none specified. Parameter count: "
                f"{len(parameters)}, point count: {len(point_vectors)}"
            )
        flags = None
        tans = None
        if tangent_vectors:
            if len(tangent_vectors) == 2 and len(point_vectors) != 2:
                tans = [tuple(tangent_vectors[0])] + [None] * (len(point_vectors) - 2) + [tuple(tangent_vectors[1])]
                flags = [True] + [False] * (len(point_vectors) - 2) + [True]
            else:
                if len(tangent_vectors) != len(point_vectors):
                    raise ValueError(
                        f"There must be one tangent for each interpolation point, "
                        f"or just two end point tangents. Tangent count: "
                        f"{len(tangent_vectors)}, point count: {len(point_vectors)}"
                    )
                tans = [tuple(t) if t is not None else (0.0, 0.0, 0.0) for t in tangent_vectors]
                flags = [t is not None for t in tangent_vectors]
        builder = _SplineInterpolator([tuple(p) for p in point_vectors], parameters, periodic, tans, flags,
                                      scale, tol)
        builder.Perform()
        if not builder.IsDone():
            raise ValueError("B-spline interpolation failed")
        crv = builder.Curve()
        return cls._of(crv, crv.first(), crv.last())

    @classmethod
    def make_bspline(cls, control_points: Iterable[VectorLike], knots: Iterable[float], degree: int,
                     weights: Iterable[float] | None = None, periodic: bool = False) -> Edge:
        """An exact B-spline edge from control points and knot data"""
        knot_list = list(knots)
        if not knot_list:
            raise ValueError("B-spline requires at least one knot")
        point_vectors = [_v(point) for point in control_points]
        unique_knots = [knot_list[0]]
        multiplicities = [1]
        for knot in knot_list[1:]:
            if abs(knot - unique_knots[-1]) <= TOLERANCE:
                multiplicities[-1] += 1
            else:
                unique_knots.append(knot)
                multiplicities.append(1)
        weights_list = list(weights) if weights is not None else None
        try:
            crv = c1.BSpline(degree, point_vectors, weights_list or None, unique_knots, multiplicities, periodic)
        except ValueError as e:
            raise ValueError(f"B-spline construction failed: {e}") from None
        return cls._of(crv, crv.first(), crv.last())

    @classmethod
    def make_spline_approx(cls, points: list[VectorLike], tol: float = 1e-3,
                           smoothing: tuple[float, float, float] | None = None, min_deg: int = 1,
                           max_deg: int = 6) -> Edge:
        """Approximate a spline through the provided points"""
        builder = _SplineApproximator([_v(p) for p in points], tol, smoothing, min_deg,
                                      max(max_deg, 6) if smoothing else max_deg)
        if not builder.IsDone():
            raise ValueError("B-spline approximation failed")
        crv = builder.Curve()
        return cls._of(crv, crv.first(), crv.last())

    @classmethod
    def make_tangent_arc(cls, start: VectorLike, tangent: VectorLike, end: VectorLike) -> Edge:
        """An arc from start, along tangent, to end"""
        p1 = _v(end)
        circ = c1.Circle(**_fitted(c1.call("curve_fit", [_v(start), _v(tangent), p1], 0.0, "tangent_arc")))
        a1 = circ.angle_of(p1)
        return cls._of(circ, 0.0, a1 if a1 > 1e-15 else c1.TWO_PI)

    @classmethod
    def make_three_point_arc(cls, point1: VectorLike, point2: VectorLike, point3: VectorLike) -> Edge:
        """An arc through three points"""
        c = _v(point3)
        circ = c1.Circle(**_fitted(c1.call("curve_fit", [_v(point1), _v(point2), c], 0.0, "three_point_arc")))
        return cls._of(circ, 0.0, circ.angle_of(c))

    # ---- Instance Methods ----

    def close(self) -> Edge | Wire:
        """Close an Edge"""
        if not self.is_closed:
            return Wire([self]).close()
        return self

    def distribute_locations(self, count: int, start: float = 0.0, stop: float = 1.0,
                             positions_only: bool = False) -> list[Location]:
        """Distribute locations along edge or wire"""
        if count < 2:
            raise ValueError("count must be two or greater")
        t_values = [start + i * (stop - start) / (count - 1) for i in range(count)]
        locations = self.locations(t_values)
        if positions_only:
            for loc in locations:
                loc.orientation = Vector(0, 0, 0)
        return locations

    def find_intersection_points(self, other: Axis | Edge | None = None,
                                 tolerance: float = TOLERANCE) -> ShapeList[Vector]:
        """The points where a 2D edge crosses itself or another 2D edge"""
        if self.is_empty:
            raise ValueError("Can't find intersections of empty edge")
        if isinstance(other, Axis):
            pos = tcast(Vector, other.position)
            self_bbox_w_edge = self.bounding_box().add(Vertex(pos).bounding_box())
            other = Edge.make_line(pos + other.direction * (-1 * self_bbox_w_edge.diagonal),
                                   pos + other.direction * self_bbox_w_edge.diagonal)
        if other is not None and not isinstance(other, Edge):
            raise ValueError("All objects must be on the same plane")
        plane = self.common_plane(other)
        if plane is None:
            raise ValueError("All objects must be on the same plane")
        a = self._node()
        if other is not None and not other.is_empty:
            b = other._node()
            hits = c1.call("curve_intersections", a.span, b.span, max(tolerance, 1e-9))
        else:
            hits = c1.call("curve_intersections", a.span, a.span, max(tolerance, 1e-9), True)

        crosses = [Vector(h[2]) for h in hits]
        valid_crosses = []
        for pnt in crosses:
            # a distance that cannot be measured is raised, never a crossing silently dropped
            if other is not None:
                if self.distance_to(pnt) <= TOLERANCE and other.distance_to(pnt) <= TOLERANCE:
                    valid_crosses.append(pnt)
            else:
                if self.distance_to(pnt) <= TOLERANCE:
                    valid_crosses.append(pnt)
        return ShapeList(valid_crosses)

    def find_tangent(self, angle: float) -> list[float]:
        """The parameters (0..1) where the tangent angle equals angle"""
        angle = angle % 360
        if self.geom_type == GeomType.LINE:
            return [0] if self.tangent_angle_at(0) == angle else []
        periodic = int(self.is_closed)
        tan_pnts: list = []
        previous_tangent = None
        discontinuities = 0.0
        for i in range(101 - periodic):
            tangent = self.tangent_angle_at(i / 100) + discontinuities * 360
            if previous_tangent is not None and abs(previous_tangent - tangent) > 300:
                discontinuities = copysign(1.0, previous_tangent - tangent)
                tangent += 360 * discontinuities
            previous_tangent = tangent
            tan_pnts.append((i / 100, tangent))
        tan_curve = Edge.make_spline(tan_pnts)
        tan_curve_bbox = tan_curve.bounding_box()
        min_range = 360 * (floor(tan_curve_bbox.min.Y / 360))
        max_range = 360 * (ceil(tan_curve_bbox.max.Y / 360))
        intercept_pnts: list[Vector] = []
        for i in range(min_range, max_range + 1, 360):
            line = Edge.make_line((0, angle + i, 0), (100, angle + i, 0))
            intercept_pnts.extend(tan_curve.find_intersection_points(line))
        return [p.X for p in intercept_pnts]

    def fix_degenerate_edges(self, precision: float) -> Wire:
        """Wire.fix_degenerate_edges of this edge as a wire: offset_2d gives an Edge where the offset is one
        edge (a full circle stays one edge here, where OCCT gives two halves), and offset(min_edge_length=)
        fixes either"""
        if self.is_empty:
            raise ValueError("Can't fix an empty edge")
        return Wire([self]).fix_degenerate_edges(precision)

    def geom_adaptor(self) -> EdgeAdaptor:
        """The curve of this edge with its native parameter"""
        if self.is_empty:
            raise ValueError("Can't find adaptor for empty edge")
        return EdgeAdaptor(self._node())

    def geom_equal(self, other: Edge, tol: float = 1e-6, num_interpolation_points: int = 5) -> bool:
        """Compare two edges for geometric equality within tolerance"""
        if not isinstance(other, Edge):
            return False
        if self.geom_type != other.geom_type:
            return False
        if (self @ 0) != (other @ 0) or (self @ 1) != (other @ 1):
            return False
        c1_, c2_ = self._node().crv, other._node().crv
        gt = self.geom_type
        if gt == GeomType.LINE:
            return True
        if gt == GeomType.CIRCLE:
            return abs(c1_.r - c2_.r) < tol and Vector(c1_.o) == Vector(c2_.o) and Vector(c1_.z) == Vector(c2_.z)
        if gt in (GeomType.ELLIPSE, GeomType.HYPERBOLA):
            return (abs(c1_.a - c2_.a) < tol and abs(c1_.b - c2_.b) < tol and Vector(c1_.o) == Vector(c2_.o)
                    and Vector(c1_.z) == Vector(c2_.z))
        if gt == GeomType.PARABOLA:
            return abs(c1_.f - c2_.f) < tol and Vector(c1_.o) == Vector(c2_.o) and Vector(c1_.z) == Vector(c2_.z)
        if gt in (GeomType.BEZIER, GeomType.BSPLINE) and isinstance(c1_, c1.BSpline) and isinstance(c2_, c1.BSpline):
            if c1_.p != c2_.p or c1_.periodic != c2_.periodic:
                return False
            if len(c1_.poles) != len(c2_.poles) or len(c1_.knots) != len(c2_.knots):
                return False
            for i in range(len(c1_.poles)):
                if Vector(c1_.poles[i]) != Vector(c2_.poles[i]):
                    return False
                w1 = c1_.weights[i] if c1_.weights else 1.0
                w2 = c2_.weights[i] if c2_.weights else 1.0
                if (c1_.weights or c2_.weights) and abs(w1 - w2) >= tol:
                    return False
            if gt == GeomType.BSPLINE:
                for i in range(len(c1_.knots)):
                    if abs(c1_.knots[i] - c2_.knots[i]) >= tol or c1_.mults[i] != c2_.mults[i]:
                        return False
            return True
        if gt == GeomType.OFFSET:
            if abs(c1_.d - c2_.d) >= tol or Vector(c1_.v) != Vector(c2_.v):
                return False
            n1, n2 = self._node(), other._node()
            return Edge(CurveEdgeNode(c1_.basis, n1.u0, n1.u1)).geom_equal(Edge(CurveEdgeNode(c2_.basis, n2.u0, n2.u1)),
                                                                          tol)
        for i in range(1, num_interpolation_points + 1):
            t = i / (num_interpolation_points + 1)
            if (self @ t) != (other @ t):
                return False
        return True

    def is_subset_of(self, other: Edge, tolerance: float = TOLERANCE, deflection: float | None = None) -> bool:
        """Does this edge lie entirely on ``other``? (see upstream)"""
        if self.is_empty or other.is_empty:
            raise ValueError("Can't compare empty edges")
        if self.wrapped is other.wrapped or (self.is_same(other) and self.wrapped.kind == other.wrapped.kind):
            return True
        return c1.call("curve_is_subset", self._node().span, other._node().span, tolerance, deflection)

    def _occt_param_at(self, position: float, position_mode: PositionMode = PositionMode.PARAMETER):
        """(curve node, native parameter at the position, is_forward)"""
        n = self._node()
        if position_mode == PositionMode.PARAMETER:
            if not self.is_forward:
                position = 1 - position
            value = position
        else:
            if not self.is_forward:
                position = self.length - position
            value = position / self.length
        crv = n.crv
        if isinstance(crv, c1.Line):
            param = n.u0 + value * (n.u1 - n.u0)
        elif isinstance(crv, c1.Circle):
            param = n.u0 + value * (n.u1 - n.u0)
        else:
            tab = n.abscissa()
            if value == 0:
                param = n.u0
            elif value == 1:
                param = n.u1
            else:
                param = tab.param_at(tab.total * value)
        return n, param, self.is_forward

    def merge(self, other: Edge, tolerance: float = TOLERANCE, deflection: float | None = None) -> Edge | None:
        """One edge in place of two that lie on the same curve and touch or overlap (see upstream)"""
        if self.is_empty or other.is_empty:
            raise ValueError("Can't merge empty edges")
        if self.wrapped is other.wrapped:
            return self
        code, span = c1.call("curve_merge", self._node().span, other._node().span, tolerance, deflection)
        if code == 0:
            return None
        if code == 1:
            return self
        if code == 2:
            return other
        if code == 3:
            return other.reversed()
        return self._placed(from_spans([span])[0])

    def param_at(self, position: float) -> float:
        """The native curve parameter at a normalized arc-length position (see upstream)"""
        return self._occt_param_at(position)[1]

    def param_at_point(self, point: VectorLike, normalize: bool = True) -> float:
        """The parameter of the location on this edge closest to `point` (see upstream)"""
        if self.is_empty:
            raise ValueError("Can't find param on empty edge")
        pnt = Vector(point)
        n = self._node()
        param_min = n.u0
        total = self.length

        def frac_of(param):
            if isinstance(n.crv, (c1.Line, c1.Circle)):
                u_value = (param - param_min) / (n.u1 - n.u0)
            else:
                u_value = n.abscissa().length_to(param) / total
            return u_value

        # Method 1: the point is a Vertex
        ends = [(n.crv.d0(n.u0), n.u0), (n.crv.d0(n.u1), n.u1)]
        if not self.is_forward:
            ends.reverse()
        p0 = tuple(pnt)
        nearest = min(ends, key=lambda e: c1.dist(e[0], p0))
        if c1.dist(nearest[0], p0) <= TOLERANCE:
            param = nearest[1]
            u_value = frac_of(param)
            normalized = u_value if self.is_forward else 1 - u_value
            return normalized if normalize else param
        separation = self.distance_to(pnt)
        if not isclose_b(separation, 0, abs_tol=TOLERANCE):
            raise ValueError(f"point ({pnt}) is {separation} from edge")
        # Method 2: project the point onto the edge
        param = _project_param(self, pnt)
        if n.crv.periodic:
            param = param_min + ((param - param_min) % n.crv.period)
        u_value = frac_of(param)
        if not self.is_forward:
            u_value = 1 - u_value
        if (self.position_at(u_value) - pnt).length < TOLERANCE:
            return u_value if normalize else param
        raise RuntimeError("Unable to find parameter, Edge is too complex (the kernel's projection of the point is "
                           "not on the edge)")

    def project_to_shape(self, target_object: Shape, direction: VectorLike | None = None,
                         center: VectorLike | None = None, hit=Hit.ALL) -> ShapeList[Edge]:
        """Project an Edge onto a Shape (see Wire.project_to_shape)"""
        if self.is_empty or not target_object:
            raise ValueError("Can't project empty Wires or to empty Shapes")
        projected_wires = Wire(self).project_to_shape(target_object, direction, center, hit)
        return projected_wires.edges()

    def reversed(self, reconstruct: bool = False) -> Edge:
        """A copy of self with the opposite orientation (reconstruct: a reversed curve instead)"""
        if self.is_empty:
            raise ValueError("An empty edge can't be reversed")
        n = self._node()
        if reconstruct:
            r, (a, b) = n.crv.reversed_with([n.u1, n.u0])
            node = CurveEdgeNode(r, min(a, b), max(a, b), n.fwd)

        else:
            node = CurveEdgeNode(n.crv, n.u0, n.u1, not n.fwd, n.src)
            # the same edge the other way round (OCCT's Reversed(): the TShape and Location kept)
            for attr in ("tsh", "loc", "kept"):
                if getattr(n, attr, None) is not None:
                    setattr(node, attr, getattr(n, attr))
        return self._placed(node)

    def to_analytic(self, tolerance: float = TOLERANCE) -> Edge:
        """This edge as a line, a circular arc or an elliptical arc, if it is one (see upstream)"""
        if self.is_empty:
            raise ValueError("Can't find the analytic form of an empty edge")
        if self.geom_type in (GeomType.LINE, GeomType.CIRCLE, GeomType.ELLIPSE, GeomType.HYPERBOLA,
                              GeomType.PARABOLA):
            return self
        span = c1.call("curve_analytic", self._node().span, tolerance)
        if span is None:
            return self
        return self._placed(from_spans([span])[0])

    def trim(self, start: float | VectorLike, end: float | VectorLike) -> Edge:
        """A new edge keeping only the section between start and end"""
        if self.is_empty:
            raise ValueError("Can't trim empty edge")
        start_u = Mixin1D._to_param(self, start, "start")
        end_u = Mixin1D._to_param(self, end, "end")
        start_point = self.position_at(start_u)
        n, parm_start, _ = self._occt_param_at(start_u)
        _, parm_end, _ = self._occt_param_at(end_u)
        lo, hi = sorted([parm_start, parm_end])
        if hi - lo <= 1e-15:
            raise ValueError("Can't trim an edge to nothing")
        trimmed_edge = Edge(CurveEdgeNode(n.crv, lo, hi))
        same_start = (trimmed_edge.position_at(0) - start_point).length < TOLERANCE
        same_direction = self.tangent_at(start_u).dot(trimmed_edge.tangent_at(0)) > 1 - TOLERANCE
        if same_start and same_direction:
            return trimmed_edge
        return trimmed_edge.reversed(reconstruct=True)

    def trim_to_length(self, start: float | VectorLike, length: float) -> Edge:
        """A new edge starting at the given position, of the given length"""
        if self.is_empty:
            raise ValueError("Can't trim empty edge")
        start_u = Mixin1D._to_param(self, start, "start")
        n = self._node()
        parm_start = self.param_at(start_u)
        if self.is_forward:
            parm_end = ops.Abscissa(n.crv, parm_start, n.u1).param_at(length)
        else:
            tab = ops.Abscissa(n.crv, n.u0, parm_start)
            parm_end = tab.param_at(tab.total - length)

        first, last = sorted([parm_start, parm_end])
        new_edge = Edge(CurveEdgeNode(n.crv, first, last))
        return new_edge if self.is_forward else new_edge.reversed(reconstruct=True)

    def trim_to_other(self, other) -> Edge:
        """The shortest Edge of self trimmed by other, or the empty Edge if they don't intersect"""
        other_obj = Vector(other) if isinstance(other, Sequence) else other
        intersections = self.intersect(other_obj)
        if not intersections:
            return Edge()
        intersection_pnts = intersections.vertices()
        self_trims = ShapeList([self.trim(0, pnt) for pnt in intersection_pnts
                                if (Vector(pnt) - self.position_at(0)).length > TOLERANCE])
        if not self_trims:
            return Edge()
        return self_trims.sort_by(Edge.length)[0]

    @property
    def is_infinite(self) -> bool:
        """Is the edge an infinite line (length > 1e100)?"""
        return self.geom_type == GeomType.LINE and self.length > 1e100

    def trim_infinite(self, half_length: float) -> Edge:
        """An infinite line trimmed to a finite length centered on its center"""
        if not self.is_infinite:
            return self
        origin = self.center()
        n = self._node()
        direction = Vector(n.crv.d) if self.is_forward else -Vector(n.crv.d)
        return Edge.make_line(origin - direction * half_length, origin + direction * half_length)


def _fitted(definition: dict) -> dict:
    """A fitted circle's definition as Circle's arguments"""
    return {k: definition[k] for k in ("o", "z", "x", "r")}

def _arc_of_conic(conic, start, end, sense):
    """(curve, u0, u1) of the arc from start to end, running counter clockwise (sense) or the conic
    turned over (upstream: GC_MakeArcOf...)"""
    if sense:
        u0, u1 = start, end
        while u1 <= u0:
            u1 += c1.TWO_PI
        s = math.floor(u0 / c1.TWO_PI) * c1.TWO_PI
        return conic, u0 - s, u1 - s
    r, (a, b) = conic.reversed_with([end, start])

    while b <= a:
        b += c1.TWO_PI
    s = math.floor(a / c1.TWO_PI) * c1.TWO_PI
    return r, a - s, b - s


def _arc_of_open(curve, start, end, sense):
    """(curve, u0, u1) as a trimmed open conic: the range sorted, the curve turned over when the
    sense and the order of the parameters disagree"""
    same_sense = sense if start < end else not sense
    if same_sense:
        return curve, min(start, end), max(start, end)
    r, (a, b) = curve.reversed_with([end, start])

    return r, min(a, b), max(a, b)


def _spline_of(d: dict) -> c1.BSpline:
    """The fork's B-spline value for a SplineCurve the kernel interface returned"""
    return c1.BSpline(d["degree"], d["poles"], d["weights"], d["knots"], d["mults"], d["periodic"])


class _SplineInterpolator:
    """Interpolation of points by a B-spline (upstream: OCCT GeomAPI_Interpolate)"""

    def __init__(self, points, parameters, periodic, tangents, flags, scale, tol):
        self.args = (points, parameters, periodic, tangents, flags, scale, tol)
        self.curve = None

    def Perform(self):  # noqa: N802
        points, parameters, periodic, tangents, flags, scale, tol = self.args
        try:
            self.curve = _spline_of(_native.interpolate_points(
                kb_.NK(), points, None if parameters is None else [float(x) for x in parameters],
                bool(periodic),
                [(0.0, 0.0, 0.0) if t is None else tuple(t) for t in tangents] if flags is not None and any(flags) else None,
                list(flags) if flags is not None and any(flags) else None, bool(scale), float(tol)))
        except KernelError:
            self.curve = None

    def IsDone(self):  # noqa: N802
        return self.curve is not None

    def Curve(self):  # noqa: N802
        return self.curve


class _SplineApproximator:
    """Approximation of points by a B-spline (upstream: OCCT GeomAPI_PointsToBSpline)"""

    def __init__(self, points, tol, smoothing, min_deg, max_deg):
        try:
            self.curve = _spline_of(_native.approximate_points(kb_.NK(), points, float(tol),
                                                               3 if smoothing else int(min_deg), int(max_deg)))
        except KernelError:
            self.curve = None

    def IsDone(self):  # noqa: N802
        return self.curve is not None

    def Curve(self):  # noqa: N802
        return self.curve


# ----------------------------------------------------------------------------- Wire

class Wire(Mixin1D):
    """A connected sequence of edges"""

    build123d_type = "Wire"
    order = 1.5

    def __init__(self, *args, **kwargs):
        curve, edge, edges, wire, sequenced, obj, label, color, parent = (None,) * 9
        if args:
            l_a = len(args)
            if isinstance(args[0], Node):
                obj, label, color, parent = args[:4] + (None,) * (4 - l_a)
            elif isinstance(args[0], Edge):
                edge, label, color, parent = args[:4] + (None,) * (4 - l_a)
            elif isinstance(args[0], Wire):
                wire, label, color, parent = args[:4] + (None,) * (4 - l_a)
            elif isinstance(args[0], Shape) and args[0].wrapped.kind == "compound" and args[0]._dim == 1:
                curve, label, color, parent = args[:4] + (None,) * (4 - l_a)
            elif isinstance(args[0], Shape):
                obj, label, color, parent = (args[0].wrapped,) + tuple(args[1:4]) + (None,) * (4 - l_a)
            elif isinstance(args[0], Iterable):
                edges, sequenced, label, color, parent = args[:5] + (None,) * (5 - l_a)
        unknown_args = ", ".join(set(kwargs.keys()).difference(
            ["curve", "wire", "edge", "edges", "sequenced", "obj", "label", "color", "parent"]))
        if unknown_args:
            raise ValueError(f"Unexpected argument(s) {unknown_args}")
        obj = kwargs.get("obj", obj)
        edge = kwargs.get("edge", edge)
        edges = kwargs.get("edges", edges)
        sequenced = kwargs.get("sequenced", sequenced)
        label = kwargs.get("label", label)
        color = kwargs.get("color", color)
        parent = kwargs.get("parent", parent)
        wire = kwargs.get("wire", wire)
        curve = kwargs.get("curve", curve)
        if edge is not None:
            edges = [edge]
        elif curve is not None:
            edges = curve.edges()
        if wire is not None:
            obj = wire.wrapped
        elif edges:
            obj = Wire._make_wire(edges, False if sequenced is None else sequenced)
        elif obj is not None:
            obj = _wire_node_of(obj)
        super().__init__(obj=obj, label="" if label is None else label, color=color, parent=parent)

    @property
    def geom_type(self) -> GeomType:
        return GeomType.OTHER

    # ---- Class Methods ----

    @classmethod
    def _make_wire(cls, edges: Iterable[Edge], sequenced: bool = False) -> WireNode:
        """A wire node from edges (connected in the order given, or sequenced)"""

        edges = [e for e in edges if not e.is_empty]
        nodes = []
        for e in edges:
            if isinstance(e, Edge):
                nodes.append(e._node())
            else:
                nodes.extend(e._nodes() if isinstance(e, Mixin1D) else
                             [_edge_node(n) for n in _leaves(e.wrapped) if n.kind == "edge"])
        if not nodes:
            raise RuntimeError("Wire is empty")
        (chain,), branched = c1.call("curve_chains", _spans(nodes), 1e-6, 2 if sequenced else 1)
        if branched:
            warnings.warn("Wire is non manifold (e.g. branching, self intersecting)", stacklevel=3)
        return OrientedWireNode([_reversed_node(nodes[i]) if flip else nodes[i] for i, flip in chain],
                                listed=tuple(i for i, _ in chain))

    @classmethod
    def combine(cls, wires: Iterable[Wire | Edge], tol: float = 1e-9) -> ShapeList[Wire]:
        """Combine a list of wires and edges into a list of Wires"""
        nodes = []
        for w in wires:
            if isinstance(w, Mixin1D):
                nodes.extend(w._nodes())
            else:
                nodes.extend(_edge_node(n) for n in _leaves(w.wrapped) if n.kind == "edge")
        groups = _chains(nodes, max(tol, 1e-7))
        return ShapeList(Wire(OrientedWireNode(g)) for g in groups)

    @classmethod
    def extrude(cls, obj: Shape, direction: VectorLike) -> Wire:
        """extrude - invalid operation for Wire"""
        raise ValueError("Wires can't be created by extrusion")

    @classmethod
    def make_circle(cls, radius: float, plane: Plane = Plane.XY) -> Wire:
        """A circle centered at the origin of plane"""
        return Wire([Edge.make_circle(radius, plane=plane)])

    @classmethod
    def make_convex_hull(cls, limits: Iterable[Edge | Vertex | VectorLike], tolerance: float = 1e-3) -> Wire:
        """The wire of minimum length enclosing the edges and points (upstream's algorithm: a convex hull
        of points along the edges, the edges trimmed where the hull leaves them)"""
        limits = list(limits)
        fragments_per_edge = int(2 / tolerance)
        points_lookup = {}
        points: list = []
        fractions = [i / (fragments_per_edge - 1) for i in range(fragments_per_edge)]
        for edge_index, edge in enumerate(limits):
            if not isinstance(edge, Edge):
                points_lookup[len(points)] = (edge_index, 0.0)
                points.append(_v(edge))
                continue
            n = edge._node()
            params = c1.call("span_params_at_fractions", n.span, fractions)
            points_lookup.update((len(points) + i, (edge_index, f)) for i, f in enumerate(fractions))
            points.extend(map(tuple, n.crv.ev(params)[:, 0].tolist()))
        hull = c1.call("convex_hull_2d", [p[:2] for p in points])
        connecting_edge_data = []
        trim_points: dict[int, list[int]] = {}
        for simplice in hull:
            edge0 = points_lookup[simplice[0]][0]
            edge1 = points_lookup[simplice[1]][0]
            if edge0 != edge1:
                trim_points.setdefault(edge0, []).append(simplice[0])
                trim_points.setdefault(edge1, []).append(simplice[1])
                connecting_edge_data.append(
                    ((edge0, points_lookup[simplice[0]][1], simplice[0]),
                     (edge1, points_lookup[simplice[1]][1], simplice[1])))
            elif abs(simplice[0] - simplice[1]) != 1:
                start_pnt = min(simplice)
                end_pnt = max(simplice)
                trim_points.setdefault(edge0, []).extend([start_pnt, end_pnt])
                connecting_edge_data.append(
                    ((edge0, points_lookup[start_pnt][1], start_pnt), (edge0, points_lookup[end_pnt][1], end_pnt)))
        trim_data = {}
        for edge_index, start_end_pnts in trim_points.items():
            s_points = sorted(start_end_pnts)
            f_points = []
            for i in range(0, len(s_points) - 1, 2):
                if s_points[i] != s_points[i + 1]:
                    f_points.append(tuple(s_points[i: i + 2]))
            trim_data[edge_index] = f_points
        connecting_edges = [Edge.make_line(points[line[0][2]], points[line[1][2]]) for line in connecting_edge_data]
        trimmed_edges = [
            tcast(Edge, limits[edge_index]).trim(points_lookup[trim_pair[0]][1], points_lookup[trim_pair[1]][1])
            for edge_index, trim_pairs in trim_data.items()
            for trim_pair in trim_pairs
        ]
        return Wire(connecting_edges + trimmed_edges, sequenced=True)

    @classmethod
    def make_ellipse(cls, x_radius: float, y_radius: float, plane: Plane = Plane.XY, start_angle: float = 360.0,
                     end_angle: float = 360.0,
                     angular_direction: AngularDirection = AngularDirection.COUNTER_CLOCKWISE,
                     closed: bool = True) -> Wire:
        """An ellipse centered at the origin of plane"""
        ellipse_edge = Edge.make_ellipse(x_radius, y_radius, plane, start_angle, end_angle, angular_direction)
        if start_angle != end_angle and closed:
            line = Edge.make_line(ellipse_edge.end_point(), ellipse_edge.start_point())
            return Wire([ellipse_edge, line])
        return Wire([ellipse_edge])

    @classmethod
    def make_polygon(cls, vertices: Iterable[VectorLike], close: bool = True) -> Wire:
        """An irregular polygon through the vertices"""
        vectors = [Vector(v) for v in vertices]
        if (vectors[0] - vectors[-1]).length > TOLERANCE and close:
            vectors.append(vectors[0])
        pairs = [(_v(a), _v(b)) for a, b in zip(vectors, vectors[1:]) if (a - b).length > TOLERANCE]
        if any(c1.dist(a, b) <= TOLERANCE * 1e-3 for a, b in pairs):
            raise ValueError("Cannot make a line of zero length")
        # the lines made by the kernel in one call
        crvs = c1.call("curve_make_many", [{"type": "line", "o": a, "d": c1.sub(b, a)} for a, b in pairs])
        return cls([Edge._of(c1.wrap(c), 0.0, c1.dist(a, b)) for c, (a, b) in zip(crvs, pairs)])

    @classmethod
    def make_rect(cls, width: float, height: float, plane: Plane = Plane.XY) -> Wire:
        """A rectangle centered on the plane's origin"""
        corners_local = [(width / 2, height / 2), (width / 2, height / -2), (width / -2, height / -2),
                         (width / -2, height / 2)]
        corners_world = [plane.from_local_coords(c) for c in corners_local]
        return Wire.make_polygon(corners_world, close=True)

    @staticmethod
    def order_chamfer_edges(reference_edge: Edge | None, edges: tuple[Edge, Edge]) -> tuple[Edge, Edge]:
        """Order the edges of a chamfer relative to a reference Edge"""
        if reference_edge:
            edge1, edge2 = edges
            if edge1 == reference_edge or edge1.geom_equal(reference_edge):
                return edge1, edge2
            if edge2 == reference_edge or edge2.geom_equal(reference_edge):
                return edge2, edge1
            raise ValueError("reference edge not in edges")
        return edges

    # ---- Instance Methods ----

    def chamfer_2d(self, distance: float, distance2: float, vertices: Iterable[Vertex],
                   edge: Edge | None = None) -> Wire:
        """Apply 2D chamfers to a planar wire"""
        if self.is_empty:
            raise ValueError("Can't chamfer empty wire")
        reference_edge = edge
        wire = self
        for v in vertices:
            if not v:
                continue
            corner = _analyze_wire_fillet_corner(wire, v)
            all_edges = corner.all_edges
            i0, i1 = corner.connected_edge_indices
            n = len(all_edges)
            # the edges in the order the boundary runs through the vertex
            if (i0 + 1) % n == i1 and not (i1 + 1) % n == i0:
                pair = (all_edges[i0], all_edges[i1])
            elif (i1 + 1) % n == i0 and not (i0 + 1) % n == i1:
                pair = (all_edges[i1], all_edges[i0])
            else:
                pair = (all_edges[min(i0, i1)], all_edges[max(i0, i1)])
            edge1, edge2 = Wire.order_chamfer_edges(reference_edge, pair)
            new = _chamfered_corner(corner, edge1, edge2, distance, distance2)
            if new is None:
                raise RuntimeError("An internal error occurred creating the chamfer")
            wire = new
        return wire

    def close(self) -> Wire:
        """Close a Wire"""
        if not self.is_closed:
            edge = Edge.make_line(self.end_point(), self.start_point())
            return Wire.combine((self, edge))[0]
        return self

    def edges(self, select: Select = Select.ALL) -> ShapeList[Edge]:
        """edges - all the edges in this Shape, in connection order"""
        if self.is_empty:
            return ShapeList()
        out = []
        for n in self._nodes():
            e = Edge(n)
            e._extracted_from(self)
            out.append(e)
        return self._select_list(out, select)

    def _select_list(self, shapes, select):
        return self._select(ShapeList(shapes), select)

    def vertices(self, select: Select = Select.ALL) -> ShapeList[Vertex]:
        if self.is_empty:
            return ShapeList()
        out = []
        nodes = self._nodes()
        listed = getattr(self.wrapped, "listed", None)
        if listed is not None and wire_fwd(self.wrapped) and len(listed) == len(nodes):
            # in the order the edges were given (OCCT's wire), the vertex of a joint the first given edge's
            nodes = [nodes[k] for k in sorted(range(len(nodes)), key=lambda k: listed[k])]
        for p in c1.call("curve_vertices", _spans(nodes), TOLERANCE):
            v = Vertex(*p)
            v._extracted_from(self)
            out.append(v)
        return self._select_list(_mark_vertices(self.wrapped, out), select)  # parity-d: corner identity

    def fillet_2d(self, radius: float, vertices: Iterable[Vertex]) -> Wire:
        """Apply 2D fillets to a planar wire"""
        if self.is_empty:
            raise ValueError("Can't fillet an empty wire")
        wire_pln = self.common_plane()
        if wire_pln is None:
            raise ValueError(f"Wire is not planar {self}")
        filleted_wire: Wire = tcast(Wire, wire_pln.to_local_coords(self))
        for vertex in vertices:
            vertex_local: Vertex = tcast(Vertex, wire_pln.to_local_coords(vertex))
            current_vertex = filleted_wire.vertices().sort_by_distance(vertex_local)[0]
            if (current_vertex.center() - vertex_local.center()).length > TOLERANCE:
                raise ValueError(f"Could not find fillet vertex on wire: {vertex}")
            filleted_wire = _fillet_wire_corner(filleted_wire, current_vertex, radius, original_vertex=vertex)
        final_wire: Wire = tcast(Wire, wire_pln.from_local_coords(filleted_wire))
        if self.is_forward != final_wire.is_forward:
            final_wire = final_wire.reversed()
        return final_wire

    def fix_degenerate_edges(self, precision: float) -> Wire:
        """Remove edges shorter than precision, closing the gaps they leave"""
        if self.is_empty:
            raise ValueError("Can't fix an empty edge")
        kept = [e for e in self.edges() if e.length > precision]
        if not kept:
            return self
        out = list(kept)
        # close gaps by moving the line ends onto their neighbours
        fixed = []
        for i, e in enumerate(out):
            nxt = out[(i + 1) % len(out)]
            if e.geom_type == GeomType.LINE and (e @ 1 - nxt @ 0).length > TOLERANCE and (
                    i + 1 < len(out) or self.is_closed):
                e = Edge.make_line(e @ 0, nxt @ 0)
            fixed.append(e)
        return Wire(fixed)

    def geom_adaptor(self) -> WireAdaptor:
        """The composite curve of this wire"""
        if self.is_empty:
            raise ValueError("Can't get geom adaptor of empty wire")
        return WireAdaptor(self._nodes())

    def _continuous_location(self, distance: float, position_mode: PositionMode) -> Location:
        """The corrected frame carried along the wire from its start"""
        remaining = distance
        if position_mode == PositionMode.PARAMETER:
            remaining *= self.length
        remaining = min(max(remaining, 0.0), self.length)
        carried = self._continuous_frames()
        edge, frame = next(carried)
        for following in carried:
            if remaining <= edge.length:
                break
            remaining -= edge.length
            edge, frame = following
        start = edge.location_at(0, frame_method=FrameMethod.CORRECTED)
        here = edge.location_at(min(remaining, edge.length), PositionMode.LENGTH, FrameMethod.CORRECTED)
        return here * start.inverse() * frame

    def _continuous_frames(self) -> Iterator[tuple[Edge, Location]]:
        frame = None
        for edge in self.order_edges():
            start = edge.location_at(0, frame_method=FrameMethod.CORRECTED)
            frame = start if frame is None else frame
            yield edge, frame
            end = edge.location_at(1, frame_method=FrameMethod.CORRECTED)
            frame = end * start.inverse() * frame

    def order_edges(self) -> ShapeList[Edge]:
        """The edges in self ordered by wire direction and orientation"""
        sorted_edges = self.edges().sort_by(self, reverse=not self.is_forward)
        ordered_edges = ShapeList([sorted_edges[0]])
        for edge in sorted_edges[1:]:
            last_edge = ordered_edges[-1]
            if abs(last_edge @ 1 - edge @ 0) < TOLERANCE:
                ordered_edges.append(edge)
            else:
                ordered_edges.append(edge.reversed())
        return ordered_edges

    def geom_equal(self, other: Wire, tol: float = 1e-6, num_interpolation_points: int = 5) -> bool:
        """Compare two wires for geometric equality within tolerance"""
        if not isinstance(other, Wire):
            return False
        edges1 = self.order_edges()
        edges2 = other.order_edges()
        if len(edges1) != len(edges2):
            return False
        return all(e1.geom_equal(e2, tol, num_interpolation_points) for e1, e2 in zip(edges1, edges2))

    def param_at(self, position: float) -> float:
        """The composite-curve parameter at the wire position"""
        target_pnt = self.position_at(position)
        found = _wire_projection(self, target_pnt)
        if found is None or (Vector(found[1]) - target_pnt).length > TOLERANCE:
            raise RuntimeError("Failed to find point on curve")
        return found[0]

    def param_at_point(self, point: VectorLike, normalize: bool = True) -> float:
        """The parameter of the point of this wire closest to point (see upstream)"""
        if self.is_empty:
            raise ValueError("Can't find point on empty wire")
        point_on_curve = Vector(point)
        separation = self.distance_to(point)
        if not isclose_b(separation, 0, abs_tol=TOLERANCE):
            raise ValueError(f"point ({point}) is {separation} from wire")
        nodes = self._nodes()
        best = _wire_closest_edge(nodes, point_on_curve)
        if best is None:
            raise ValueError("point is not on Wire")
        idx, u = best
        n = nodes[idx]
        lo, hi = (n.u0, u) if n.fwd else (u, n.u1)
        distance_along_wire = abs(ops.length(n.crv, lo, hi)) + sum(span_lengths(nodes[:idx]))

        u_value = distance_along_wire / self.length
        normalized = u_value if self.is_forward else 1 - u_value
        return normalized if normalize else self.param_at(normalized)

    def _edge_at(self, position: float, position_mode: PositionMode = PositionMode.PARAMETER):
        """(edge, arc-length fraction along it) at the position along the wire"""
        if position_mode == PositionMode.PARAMETER:
            if not self.is_forward:
                position = 1.0 - position
            distance = position * self.length
        else:
            if not self.is_forward:
                position = self.length - position
            distance = position
        self_edges = self.edges()
        edge_lengths = [e.length for e in self_edges]
        cumulative_lengths = []
        total = 0.0
        for edge_length in edge_lengths:
            total += edge_length
            cumulative_lengths.append(total)
        if distance <= 0.0:
            edge_idx = 0
            local_dist = 0.0
        elif distance >= total:
            edge_idx = len(self_edges) - 1
            local_dist = edge_lengths[edge_idx]
        else:
            edge_idx = bisect_right(cumulative_lengths, distance)
            prev_cum = cumulative_lengths[edge_idx - 1] if edge_idx > 0 else 0.0
            local_dist = distance - prev_cum
        target_edge = self_edges[edge_idx]
        local_frac = 0.0 if target_edge.length == 0 else (local_dist / target_edge.length)
        return target_edge, local_frac

    def _occt_param_at(self, position: float, position_mode: PositionMode = PositionMode.PARAMETER):
        """(edge node, native parameter on it, edge is_forward) at the position along the wire"""
        target_edge, local_frac = self._edge_at(position, position_mode)
        occt_edge_param = target_edge.param_at(local_frac)
        return target_edge._node(), occt_edge_param, target_edge.is_forward

    def project_to_shape(self, target_object: Shape, direction: VectorLike | None = None,
                         center: VectorLike | None = None, hit=Hit.ALL) -> ShapeList[Wire]:
        """Project the wire onto a shape (see upstream)"""
        if self.is_empty or not target_object:
            raise ValueError("Can't project empty Wires or to empty Shapes")
        if direction is not None and center is None:
            direction_vector = Vector(direction).normalized()
        elif center is not None and direction is None:
            direction_vector = None
        else:
            raise ValueError("Provide exactly one of direction or center")
        if hit == Hit.VISIBLE:
            if direction_vector is None:
                raise ValueError("Hit.VISIBLE needs a direction, not a center")
            from .silhouette import visible_curves

            return visible_curves(self, target_object, direction_vector)
        from ._project import project_wire

        output_wires = project_wire(self, target_object, direction_vector, None if center is None else Vector(center))
        if len(output_wires) > 1:
            output_wires_distances = []
            planar_wire_center = self.center()
            for output_wire in output_wires:
                output_wire_center = output_wire.center()
                if direction_vector is not None:
                    output_wire_direction = (output_wire_center - planar_wire_center).normalized()
                    if output_wire_direction.dot(direction_vector) >= 0:
                        output_wires_distances.append((output_wire, (output_wire_center - planar_wire_center).length))
                else:
                    output_wires_distances.append((output_wire, (output_wire_center - Vector(center)).length))
            output_wires_distances.sort(key=lambda x: x[1])
            output_wires = ShapeList([w[0] for w in output_wires_distances])
        if callable(hit):
            output_wires = ShapeList(hit(output_wires))
        elif hit == Hit.NEAREST:
            output_wires = output_wires[:1]
        elif hit == Hit.FARTHEST:
            output_wires = output_wires[-1:]
        return ShapeList([w.clean() for w in output_wires])

    def reversed(self) -> Wire:
        """A copy of self with the opposite orientation (the edges listed the other way round, each
        reversed; positions along the wire are unchanged, as upstream's are)"""
        if self.is_empty:
            raise ValueError("An empty wire can't be reversed")
        w = self.wrapped
        nodes = [_edge_node(e) for e in w.edges] if isinstance(w, WireNode) else self._nodes()
        return self._placed(OrientedWireNode(nodes, not wire_fwd(w)))

    def stitch(self, other: Wire) -> Wire:
        """Attempt to stitch wires"""
        if self.is_empty or not other:
            raise ValueError("Can't stitch empty wires")
        return self.__class__(list(self.edges()) + list(other.edges()))

    def _to_bspline(self) -> Edge:
        """Collapse this wire into a single BSpline edge (internal use, see upstream)"""
        if self.is_empty:
            raise ValueError("Can't convert an empty wire")
        try:
            crv = join_bsplines(self._nodes())
        except ValueError as exc:
            raise RuntimeError("Failed to build bspline.") from exc

        edge = _bspline_edge(crv)
        if edge is None:  # never from _bspline_edge itself, which raises with the cause
            raise RuntimeError("Failed to build bspline.")
        return edge

    def trim(self, start: float | VectorLike, end: float | VectorLike) -> Wire:
        """Trim a wire between [start, end] normalized over total length"""
        start_u = Mixin1D._to_param(self, start, "start")
        end_u = Mixin1D._to_param(self, end, "end")
        start_u, end_u = sorted([start_u, end_u])
        ordered_edges = self.edges().sort_by(self)
        if not self.is_forward:
            ordered_edges = ShapeList(edge.reversed() for edge in ordered_edges)
        if len(ordered_edges) == 1:
            return Wire([ordered_edges[0].trim(start_u, end_u)])
        total_length = self.length
        start_len = start_u * total_length
        end_len = end_u * total_length
        trimmed_edges = []
        cur_length = 0.0
        for edge in ordered_edges:
            edge_len = edge.length
            edge_start = cur_length
            edge_end = cur_length + edge_len
            cur_length = edge_end
            if edge_end <= start_len or edge_start >= end_len:
                continue
            if edge_start >= start_len and edge_end <= end_len:
                trimmed_edges.append(edge)
            else:
                trim_start_len = max(start_len, edge_start)
                trim_end_len = min(end_len, edge_end)
                u0 = (trim_start_len - edge_start) / edge_len
                u1 = (trim_end_len - edge_start) / edge_len
                if abs(u1 - u0) > TOLERANCE:
                    trimmed_edges.append(edge.trim(u0, u1))
        return Wire(trimmed_edges)


def _wire_closest_edge(nodes, point) -> tuple[int, float] | None:
    """(index, native parameter) of the point of the wire's edges nearest to point (upstream:
    BRepExtrema_DistShapeShape)"""
    if not nodes:
        return None
    (i, u, _), = c1.call("curve_nearest", _spans(nodes), [tuple(point)], 1e-12)
    return i, u

def _wire_projection(wire: Wire, point) -> tuple[float, tuple] | None:
    """(composite parameter, point) of the point of the wire nearest to point (upstream: Extrema_ExtPC
    on the wire's composite curve)"""
    nodes = wire._nodes()
    hit = _wire_closest_edge(nodes, point)
    if hit is None:
        return None
    i, u = hit
    return WireAdaptor(nodes).param_of(i, u), nodes[i].crv.d0(u)


def _wire_node_of(obj: Node) -> Node | None:
    if isinstance(obj, OrientedWireNode):
        return obj
    if isinstance(obj, WireNode):
        return OrientedWireNode(as_curve_nodes(obj.edges))
    if isinstance(obj, EdgeNode):
        return OrientedWireNode([_edge_node(obj)])
    if isinstance(obj, CompoundNode):
        es = []
        for leaf in _leaves(obj):
            if leaf.kind == "edge":
                es.append(_edge_node(leaf))
            elif leaf.kind == "wire":
                ws = as_curve_nodes(leaf.edges)
                es += ws if wire_fwd(leaf) else [_reversed_node(e) for e in reversed(ws)]
        return OrientedWireNode(es) if es else None
    return obj


def _chains(nodes, tol: float) -> list[list]:
    """Group edges into connected chains, each ordered and oriented end to start"""
    nodes = as_curve_nodes(nodes)
    if not nodes:
        return []
    groups, _ = c1.call("curve_chains", _spans(nodes), tol, 0)
    return [[_reversed_node(nodes[i]) if flip else nodes[i] for i, flip in g] for g in groups]

def edges_to_wires(edges: Iterable[Edge], tol: float = 1e-6) -> ShapeList[Wire]:
    """Convert edges to a list of wires"""
    return Wire.combine([e for e in edges if not e.is_empty], tol)


def offset_topods_face(face, amount: float):
    """Offset a face (by the active kernel)"""
    raise kb_.unsupported("offset_topods_face", "use offset(face, amount)")


def topo_explore_connected_edges(edge: Edge, parent: Shape | None = None,
                                 continuity: ContinuityLevel = ContinuityLevel.C0) -> ShapeList[Edge]:
    """Edges connected to the given edge with at least the requested continuity"""
    parent = parent if parent is not None else edge.topo_parent
    if parent is None:
        raise ValueError("edge has no valid parent")
    if not edge:
        raise ValueError("edge is empty")
    candidates = [e for e in parent.edges() if not e.is_empty]
    own = None
    for e in candidates:
        if e.is_same(edge) or e.geom_equal(edge) or (e.length - edge.length == 0 and (e @ 0.5 - edge @ 0.5).length < 1e-9):
            own = e
            break
    reloc = None
    if own is None:
        # a moved copy (the parent's edge at another Location): the answer is moved along
        from . import _topods  # pylint: disable=import-outside-toplevel

        own = next((e for e in candidates if _topods.is_partner(e.wrapped, edge.wrapped)), None)
        if own is None:
            return ShapeList()
        reloc = _topods.loc_of(edge.wrapped).Multiplied(_topods.loc_of(own.wrapped).Inverted())
        found = topo_explore_connected_edges(own, parent, continuity)
        return ShapeList(Edge(_topods.moved(e.wrapped, reloc)) for e in found)
    out = []
    ends = [(own @ 0, 0.0), (own @ 1, 1.0)]
    for e in candidates:
        if e.is_same(own) or e is own:
            continue
        for p, u in ends:
            for q, v in ((e @ 0, 0.0), (e @ 1, 1.0)):
                if (p - q).length <= TOLERANCE:
                    level = _continuity_at(own, u, e, v)
                    if level >= continuity:
                        out.append(e)
                    break
            else:
                continue
            break
    return ShapeList(out)


def _continuity_at(e1: Edge, u1: float, e2: Edge, u2: float) -> ContinuityLevel:
    t1, t2 = e1.tangent_at(u1), e2.tangent_at(u2)
    if t1.cross(t2).length > 1e-6:
        return ContinuityLevel.C0
    k1 = e1.derivative_at(u1, 2)
    k2 = e2.derivative_at(u2, 2)
    d1, d2 = e1.derivative_at(u1, 1).length, e2.derivative_at(u2, 1).length
    c1v = k1 - t1 * k1.dot(t1)
    c2v = k2 - t2 * k2.dot(t2)
    if d1 > 0 and d2 > 0 and (c1v / (d1 * d1) - c2v / (d2 * d2)).length <= 1e-6:
        return ContinuityLevel.C2
    return ContinuityLevel.C1


def topo_explore_connected_faces(edge: Edge, parent: Shape | None = None) -> list:
    """Given an edge extracted from a Shape, the faces connected to it"""
    if not edge:
        raise ValueError("Can't explore from an empty edge")
    parent = parent if parent is not None else edge.topo_parent
    if not parent:
        raise ValueError("edge has no valid parent")
    mid = edge @ 0.5

    def faces_of(container):
        out = []
        for f in container.faces():
            for e in f.edges():
                if e.is_same(edge) or (abs(e.length - edge.length) <= 1e-7 * max(1.0, edge.length)
                                       and (e @ 0.5 - mid).length <= 1e-6):
                    out.append(f)
                    break
        return out

    found = faces_of(parent)
    owner = getattr(edge, "topo_owner", None)
    if not found and owner is not None and owner is not parent:
        # a moved copy of the parent's edge: its faces are those of the (moved) shape it came from
        found = faces_of(owner)
    return found


# ----------------------------------------------------------------------------- 2D fillets and chamfers

from dataclasses import dataclass  # noqa: E402


@dataclass(frozen=True)
class _WireFilletCorner:
    """Context needed to fillet a single planar wire corner."""

    wire: Wire
    vertex: Vertex
    all_edges: ShapeList[Edge]
    connected_edges: ShapeList[Edge]
    connected_edge_indices: list[int]


@dataclass(frozen=True)
class _WireFilletSolution:
    """Replacement edges for a filleted wire corner."""

    trimmed_edges: list[Edge | None]
    fillet_edge: Edge


def _at(edge: Edge, vertex: Vertex) -> bool:
    p = Vector(vertex)
    return min((edge @ 0 - p).length, (edge @ 1 - p).length) < TOLERANCE


def _analyze_wire_fillet_corner(wire: Wire, vertex: Vertex, *, original_vertex: Vertex | None = None
                                ) -> _WireFilletCorner:
    """Collect the topology needed to fillet a single wire corner."""
    all_edges = wire.edges()
    connected_edges = all_edges.filter_by(lambda edge: _at(edge, vertex))
    vertex_label = str(original_vertex if original_vertex is not None else vertex)
    if not connected_edges:
        raise ValueError(f"Could not find shared vertex on wire: {vertex_label}")
    if len(connected_edges) != 2:
        raise ValueError(f"Vertex must connect exactly two edges: {vertex_label}")
    connected_edge_indices = [all_edges.index(e) for e in connected_edges]
    return _WireFilletCorner(wire=wire, vertex=vertex, all_edges=all_edges, connected_edges=connected_edges,
                             connected_edge_indices=connected_edge_indices)


def _split_edge_at_vertex(edge: Edge, split_vertex: Vertex) -> list[Edge]:
    """Split an edge at a point on it: the pieces either side"""
    u = edge.param_at_point(Vector(split_vertex))
    if u <= 1e-9 or u >= 1 - 1e-9:
        return [edge]
    return [edge.trim(0.0, u), edge.trim(u, 1.0)]


def _wire_fillet_corner_is_tangent_continuous(corner: _WireFilletCorner) -> bool:
    """Determine if two incident edges are tangent-continuous at a corner."""
    tangent0 = corner.connected_edges[0].tangent_at(corner.vertex)
    tangent1 = corner.connected_edges[1].tangent_at(corner.vertex)
    if tangent0.cross(tangent1).length > TOLERANCE:
        return False
    sample_length = min(edge.length for edge in corner.connected_edges) * 1e-3
    sample_length = min(sample_length, *(edge.length * 0.25 for edge in corner.connected_edges))
    sample_length = max(sample_length, TOLERANCE * 100)
    reflected_points = []
    for edge in corner.connected_edges:
        if ((edge @ 0) - Vector(corner.vertex)).length < TOLERANCE:
            sample_point = edge.position_at(sample_length, PositionMode.LENGTH)
        else:
            sample_point = edge.position_at(edge.length - sample_length, PositionMode.LENGTH)
        reflected_points.append(Vector(corner.vertex) * 2 - Vector(sample_point))
    return min(
        corner.connected_edges[1].distance_to(reflected_points[0]),
        corner.connected_edges[0].distance_to(reflected_points[1]),
    ) <= max(TOLERANCE * 10, sample_length * 0.25)


def _solve_wire_fillet_corner_geom2dgcc_circ2d2tanrad(corner: _WireFilletCorner, radius: float
                                                      ) -> _WireFilletSolution | None:
    """The fillet arc of the corner from the tangent-arc solver (upstream: Geom2dGcc_Circ2d2TanRad)"""
    from .constrained_lines import _make_2tan_rad_arcs

    # the solver's own failure is raised with its cause; only "no tangent arc of this radius" is None
    fillet_arcs = _make_2tan_rad_arcs(*corner.connected_edges, radius=radius, sagitta=Sagitta.BOTH,
                                      edge_factory=Edge)
    if not fillet_arcs:
        return None
    fillet_arc = fillet_arcs.sort_by_distance(corner.vertex)[0]
    trimmed = []
    for connected_edge in corner.connected_edges:
        other_vertex = [v for v in connected_edge.vertices()
                        if (Vector(v) - Vector(corner.vertex)).length > TOLERANCE][0]
        fillet_vertex = fillet_arc.vertices().sort_by_distance(connected_edge)[0]
        pieces = _split_edge_at_vertex(connected_edge, fillet_vertex)
        trimmed.append(next((p for p in pieces if _at(p, other_vertex) and not _at(p, corner.vertex)), None))
    return _WireFilletSolution(trimmed_edges=trimmed, fillet_edge=fillet_arc)


def _splice_wire_fillet_corner(corner: _WireFilletCorner, solution: _WireFilletSolution) -> Wire:
    """Replace two connected edges with a fillet and rebuild the wire."""
    all_edges = list(corner.all_edges)
    indices_to_remove = set()
    for i, trimmed in enumerate(solution.trimmed_edges):
        edge_idx = corner.connected_edge_indices[i]
        if trimmed is None:
            indices_to_remove.add(edge_idx)
            continue
        all_edges[edge_idx] = trimmed
    n = len(all_edges)
    if corner.connected_edge_indices[1] == (corner.connected_edge_indices[0] + 1) % n:
        insert_index = corner.connected_edge_indices[0] + 1
    else:
        insert_index = corner.connected_edge_indices[1] + 1
    for idx in sorted(indices_to_remove, reverse=True):
        all_edges.pop(idx)
        if idx < insert_index:
            insert_index -= 1
    all_edges.insert(insert_index, solution.fillet_edge)
    return Wire(all_edges)


def _fillet_wire_corner(wire: Wire, vertex: Vertex, radius: float, *, original_vertex: Vertex | None = None
                        ) -> Wire:
    """Fillet a single planar wire corner."""
    corner = _analyze_wire_fillet_corner(wire, vertex, original_vertex=original_vertex)
    if _wire_fillet_corner_is_tangent_continuous(corner):
        return wire
    vertex_label = str(original_vertex if original_vertex is not None else vertex)
    solution = _solve_wire_fillet_corner_geom2dgcc_circ2d2tanrad(corner, radius)
    if solution is not None:
        new_wire = _splice_wire_fillet_corner(corner, solution)
        if not wire.is_closed or new_wire.is_closed:
            return new_wire
    if solution is None:
        raise ValueError(f"Fillet algorithm failed for {vertex_label} with radius {radius}")
    raise ValueError("Filleting failed to create a closed wire.")


def _chamfered_corner(corner: _WireFilletCorner, edge1: Edge, edge2: Edge, d1: float, d2: float) -> Wire | None:
    """The wire with the corner cut by a line d1 along edge1 and d2 along edge2 from the vertex"""
    p = Vector(corner.vertex)
    cut = []
    for e, d in ((edge1, d1), (edge2, d2)):
        if d >= e.length - TOLERANCE:
            return None
        if (e @ 0 - p).length < TOLERANCE:
            keep = e.trim(d / e.length, 1.0)
            end = keep @ 0
        else:
            keep = e.trim(0.0, 1 - d / e.length)
            end = keep @ 1
        cut.append((e, keep, end))
    all_edges = list(corner.all_edges)
    idx = {i: all_edges[i] for i in corner.connected_edge_indices}
    for e, keep, _ in cut:
        for i, ee in idx.items():
            if ee is e or ee.is_same(e) or (ee @ 0.5 - e @ 0.5).length < TOLERANCE:
                all_edges[i] = keep
    chamfer = Edge.make_line(cut[0][2], cut[1][2])
    i0, i1 = corner.connected_edge_indices
    n = len(all_edges)
    insert_index = i0 + 1 if i1 == (i0 + 1) % n else i1 + 1
    all_edges.insert(insert_index, chamfer)
    try:
        return Wire(all_edges)
    except ValueError as exc:
        raise RuntimeError("An internal error occurred creating the chamfer") from exc


def _bspline_edge(crv) -> Edge:
    """An edge of a whole B-spline (upstream: BRepBuilderAPI_MakeEdge); a failure is raised with its cause"""
    try:
        return Edge(CurveEdgeNode(crv, crv.first(), crv.last()))
    except (ValueError, TypeError) as exc:
        raise RuntimeError("Failed to build bspline.") from exc


_CLS["Edge"] = Edge
_CLS["Wire"] = Wire


def __getattr__(name: str):
    """Upstream helpers the faber backend has not ported: importable, refused when used"""
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _bridge

    return _bridge.missing(f"{__name__}.{name}")

"""
build123d topology

name: uv_write.py
by:   Gumyr (upstream); faber backend rewrite of the kernel-facing parts

desc:

    Write flat shapes into a face's parameter space.

    A planar Edge, Wire or Face drawn on Plane.XY is mapped into the (u, v)
    domain of a target face and written onto its surface. A UVFrame is a flat
    coordinate system laid onto a face at a Location: the flat origin lands on
    the location's position and the flat x axis runs along its x direction.
    Behind the frame is a map from flat (x, y) to (u, v), of one of two kinds:

    * a Matrix, for surfaces whose development is affine. A plane's map is
      rigid; a cylinder's is the isometry that unrolls it, with u running at
      1/radius per unit of arc.
    * a callable, for anything else. A cone unrolls exactly into a sector
      about its apex, a sphere takes an azimuthal equidistant projection
      about the origin, and every other surface takes its exponential map:
      a flat point at bearing b and distance d lands d along the geodesic
      that leaves the origin at bearing b.

    On the faber backend the geometry is the kernel's (ICadKernel's flat
    development: flat_frame / flat_to_uv / uv_to_flat / write_flat_edges):
    the maps, the written edges (the surface's own curves where the image is
    exact in 3D, otherwise curves interpolated through surface points and
    refined until within the frame's tolerance), seam cuts and the check that
    a shape does not wrap round further than a period. Faces are written here
    by imprinting the written outline onto (a patch of) the target's surface
    and keeping the region it bounds.

license:

    Copyright 2026 Gumyr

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

import math
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError

from build123d._knodes import EdgeNode, FaceNode, WireNode
from build123d.geometry import TOLERANCE, Location, Matrix, Vector

from . import _bridge as kb_
from . import _bridge_faces as bf
from .one_d import Edge, Wire
from .shape_core import ShapeList

if TYPE_CHECKING:  # pragma: no cover
    from .two_d import Face

PointMap = Callable[[float, float], tuple[float, float]]
"""A map from flat (x, y) to the (u, v) parameters of a surface"""

_KINDS = {"plane": 1, "cylinder": 2, "cone": 3, "sphere": 4, "torus": 5, "nurbs": 6}
_ROUNDING = 64 * sys.float_info.epsilon
"""Relative rounding of a parameter value: two values this near (relative to their size) are one value written
twice, not two places (the kernel's own ROUNDING)"""
XY_PLANE = (1, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], True)
"""Plane.XY as a surface value (its (u, v) its x and y)"""


def _face_cls():
    from .two_d import Face

    return Face


# ---------------------------------------------------------------------------
# values to and from the kernel's flat development
# ---------------------------------------------------------------------------


def surface_def(S) -> tuple[int, list[float], bool]:
    """A face's surface (``_bridge_faces.Surf``) as ICadKernel's surface value: (kind, numbers, sense)"""
    kind = _KINDS[S.kind]
    if kind == 6:
        nb = S.nurbs
        data = [1.0 if nb.rational else 0.0, nb.nu, nb.nv, len(nb.uk), len(nb.vk), *nb.uk, *nb.vk]
        for row in nb.grid:
            for q in row:
                data.extend(q)
        return kind, data, bool(S.sense)
    data = [*S.O, *S.X, *S.Y]
    if kind in (2, 4):
        data.append(S.r)
    elif kind == 3:
        data.extend((S.r, S.a))
    elif kind == 5:
        data.extend((S.R, S.r))
    return kind, data, bool(S.sense)


def edge_pieces(edges) -> list[list]:
    """Edges (or edge nodes) as the kernel's edge pieces"""
    out = []
    for e in edges:
        node = e.wrapped if hasattr(e, "wrapped") else e
        out.append([(k, list(v)) for k, v in node.pieces])
    return out


def edges_of(pieces: list[list]) -> list[Edge]:
    """Edges from the kernel's edge pieces"""
    return [Edge(EdgeNode(pcs)) for pcs in pieces]


def refusal(err: KernelError) -> Exception:
    """A kernel refusal of flat development as build123d raises it (ValueError for bad input)"""
    message = err.message.split(": ", 1)[1] if ": " in err.message else err.message
    return ValueError(message) if err.code == "InvalidInput" else RuntimeError(message)


def _matrix6(mapping: Matrix) -> list[float]:
    a = mapping.multiply(Vector(0, 0, 0))
    ex = mapping.multiply(Vector(1, 0, 0)) - a
    ey = mapping.multiply(Vector(0, 1, 0)) - a
    return [ex.X, ey.X, a.X, ex.Y, ey.Y, a.Y]


def _from6(m) -> Matrix:
    return Matrix([[m[0], m[1], 0, m[2]], [m[3], m[4], 0, m[5]], [0, 0, 1, 0]])


def _kernel():
    return kb_.NK()


def kernel_frame(surface: tuple, mapping, tolerance: float = 1e-4):
    """The kernel's frame on a surface value under a Matrix, six affine numbers or a callable"""
    if isinstance(mapping, _native.FlatFrame):
        return mapping
    if isinstance(mapping, Matrix):
        return _native.FlatFrame.affine(_kernel(), surface, _matrix6(mapping), tolerance)
    if isinstance(mapping, (list, tuple)):
        return _native.FlatFrame.affine(_kernel(), surface, [float(c) for c in mapping], tolerance)
    return _native.FlatFrame.custom(_kernel(), surface, mapping, tolerance)


def frame_at(face: Face, location: Location, tolerance: float = 1e-4, exponential: bool = False):
    """The kernel's frame of a face at a location (map chosen from the face's geometry)

    Raises:
        ValueError: the location is not on the face's surface
    """
    face.param_at_point(location.position, normalize=False)
    try:
        return _native.FlatFrame.at(_kernel(), surface_def(face._surf()), tuple(location.position),
                                    tuple(location.x_axis.direction), tolerance, exponential)
    except KernelError as e:
        raise refusal(e) from None


def write(kf, edges, split: bool = False) -> tuple[list[Edge], list[int]]:
    """Flat edges written through a kernel frame: (written edges, the flat edge each came from)"""
    try:
        pieces, source = kf.write(edge_pieces(edges), split)
    except KernelError as e:
        raise refusal(e) from None
    return edges_of(pieces), source


def develop(kf, loops, u_ref: float = 0.0, samples: int = 32) -> list[list[Edge]]:
    """Loops of edges on a frame's surface laid out flat (the inverse of its map), loop by loop"""
    flat, offsets = [], [0]
    for loop in loops:
        flat.extend(loop)
        offsets.append(len(flat))
    try:
        pieces = kf.develop(edge_pieces(flat), offsets, u_ref, samples)
    except KernelError as e:
        raise refusal(e) from None
    edges = edges_of(pieces)
    return [edges[a:b] for a, b in zip(offsets, offsets[1:])]


def _in_order(edges: list[Edge]) -> Wire:
    """Written edges of one loop of a face, in the loop's own order and sense, as a wire - not chained
    again: a flat face left by booleans has its edges' ends a little apart, within the tolerance of the
    vertex between them, and two lobes of an outline may touch at a point"""
    return Wire(WireNode([e.wrapped for e in edges]))


def _point_map(kf) -> PointMap:
    """A kernel frame's map as a callable"""

    def to_uv(x: float, y: float) -> tuple[float, float]:
        try:
            u, v = kf.to_uv([(x, y)])[0]
        except KernelError as e:
            raise refusal(e) from None
        return float(u), float(v)

    return to_uv


def _inverse_map(kf) -> PointMap:
    def to_flat(u: float, v: float) -> tuple[float, float]:
        try:
            x, y = kf.to_flat([(u, v)])[0]
        except KernelError as e:
            raise refusal(e) from None
        return float(x), float(y)

    return to_flat


class UVFrame:
    """A flat coordinate system laid onto a face

    ``mapping`` takes a flat (x, y) to the face's (u, v): a ``Matrix`` applied to ``Vector(x, y, 0)`` and read
    back as (u, v), for surfaces whose development is affine, or any callable for the rest.

    Args:
        face (Face): the face written onto
        mapping (Matrix | PointMap): flat (x, y) to (u, v)
        tolerance (float, optional): largest 3D error allowed when a curve's image has to be interpolated.
            Defaults to 1e-4.
    """

    def __init__(self, face: Face, mapping: Matrix | PointMap, tolerance: float = 1e-4, _kf=None):
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        if face is None or face.is_empty:
            raise ValueError("a frame needs a face")
        self.face = face
        self.mapping = mapping
        self.tolerance = tolerance
        self._S = face._surf()
        self._kf = _kf if _kf is not None else kernel_frame(surface_def(self._S), mapping, tolerance)

    @classmethod
    def at(cls, face: Face, location: Location, tolerance: float = 1e-4) -> UVFrame:
        """The frame of a face whose flat origin sits at a location (map chosen from the face's geometry)"""
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        kf = frame_at(face, location, tolerance)
        mapping = _from6(kf.matrix) if kf.kind == "affine" else _point_map(kf)
        return cls(face, mapping, tolerance, _kf=kf)

    # ---- points ----

    def to_uv(self, x: float, y: float) -> Vector:
        if isinstance(self.mapping, Matrix):
            return self.mapping.multiply(Vector(x, y, 0))
        return Vector(*self.mapping(x, y), 0)

    def lift(self, planar: Face) -> Face:
        """A planar face's image on the uv plane (x as u, y as v)"""
        Face = _face_cls()
        kf = self._kf
        lifted = kernel_frame(XY_PLANE, kf.matrix if kf.kind == "affine" else self.mapping, self.tolerance)
        wires = [_in_order(write(lifted, w.edges())[0]) for w in [planar.outer_wire(), *planar.inner_wires()]]
        return Face(wires[0], wires[1:])

    # ---- writing ----

    def write_edge(self, edge: Edge) -> Edge:
        """The planar edge written onto the face's surface"""
        return write(self._kf, [edge])[0][0]

    def write_wire(self, wire: Wire) -> Wire:
        """The planar wire written onto the face, cut where it crosses the surface's seam"""
        return Wire(write(self._kf, wire.order_edges(), True)[0])

    def write_face(self, planar: Face) -> ShapeList[Face]:
        """The planar face written onto the face's surface, holes included: one face, across the seam of a
        periodic surface or not, and all the way round one, where its two sides meet in a seam edge; a shape
        spanning more than a turn without overlapping itself (a helical band) one face per period it reaches"""
        if self._S.u_periodic or self._S.v_periodic:
            pieces, around = self._period_pieces(planar)
            if pieces is not None:
                identity = UVFrame(self.face, Matrix(), self.tolerance)
                return ShapeList(f for piece in pieces for f in identity._write_one(piece, False))
            if around:
                return self._fitted(*around)._write_one(planar, True)
            return self._write_one(planar, False)
        return self._write_one(planar, False)

    def _fitted(self, lifted: Face, a: int) -> UVFrame:
        """The frame of a shape going once round the surface along parameter a, its map scaled along a about the
        shape's low side so that its two sides are a period apart exactly (build123d 0.14's UVFrame._fitted).
        Sides that meet on the surface can be further from a period apart in parameter than a hair, and on a
        small surface they are; the scaling moves nothing further on the surface than the sides were apart. Upstream
        leaves sides within a hair alone because it builds the seam edge from the surface's own iso-curve; here the
        written sides themselves meet in the seam edge, so they are made a period apart always.

        A side on a seam line is on it only when it is there to the rounding of its parameter; one a hair off the
        line is written where it is, never moved onto it (0.14's _as_good_as_on_seam moves sides within 2e-6: not
        followed, it would move the shape)."""
        along = [v.X if a == 0 else v.Y for v in lifted.vertices()]
        low, width = min(along), max(along) - min(along)
        period = 2 * math.pi
        start = self._S.natural_range()[a][0]
        past = low - start - round((low - start) / period) * period
        if abs(past) > _ROUNDING * max(1.0, abs(low), abs(start) + period):
            past = 0.0
        if width == period and past == 0.0:
            return self
        scale = period / width
        scales = [1.0, 1.0]
        scales[a] = scale
        offset = [0.0, 0.0]
        offset[a] = low * (1 - scale) - past
        fit = Matrix([[scales[0], 0, 0, offset[0]], [0, scales[1], 0, offset[1]], [0, 0, 1, 0]])
        if isinstance(self.mapping, Matrix):
            fitted = fit.multiply(self.mapping)
        else:
            unfitted = self.mapping

            def fitted(x: float, y: float) -> tuple[float, float]:
                uv = fit.multiply(Vector(*unfitted(x, y), 0))
                return uv.X, uv.Y

        return UVFrame(self.face, fitted, self.tolerance)

    def _period_pieces(self, planar: Face):
        """A shape spanning a whole period or more of the surface, not going once round it: its image on the uv
        plane cut at every seam line it crosses, each piece moved by whole periods into the surface's own
        range; None for any other shape

        Raises:
            ValueError: the shape would overlap itself wrapped round the surface
        """
        periods = [axis for axis, on in ((0, self._S.u_periodic), (1, self._S.v_periodic)) if on]
        period = 2 * math.pi
        if self._kf.kind != "affine":
            # a map that jumps by half a period between near points of an edge: the shape surrounds a pole
            for edge in planar.edges():
                points = [edge.position_at(i / 64) for i in range(65)]
                try:
                    uvs = self._kf.to_uv([(p.X, p.Y) for p in points]).tolist()
                except KernelError as e:
                    raise refusal(e) from None
                if any(abs(b[a] - c[a]) > period / 2 for b, c in zip(uvs, uvs[1:]) for a in periods):
                    raise ValueError("the map jumps along an edge of the shape: it surrounds a pole of the face, or "
                                     "reaches the far side of the surface")
        lifted = self.lift(planar)
        box = lifted.bounding_box()
        lows, highs = (box.min.X, box.min.Y), (box.max.X, box.max.Y)
        around = [a for a in periods if self._meets_itself(lifted, a, period)]
        if around:
            if len(around) > 1:
                raise ValueError("a shape going all the way round the face both ways cannot be written")
            for b in periods:
                if b == around[0]:
                    continue
                # lying across the other seam as well is not written (0.14's _write_around)
                start = self._S.natural_range()[b][0]
                turns = math.floor((lows[b] - start + 1e-6) / period)
                if highs[b] - turns * period > start + period + 1e-6:
                    raise ValueError("a shape going all the way round the face one way and lying across its seam the "
                                     "other cannot be written")
            return None, (lifted, around[0])  # once round, its sides one seam edge
        wide = [a for a in periods if highs[a] - lows[a] >= period - 1e-9]
        if not wide:
            return None, False
        for a in wide:
            for k in range(1, math.ceil((highs[a] - lows[a]) / period) + 1):
                shift = [0.0, 0.0, 0.0]
                shift[a] = k * period
                common = kb_.faces_boolean("intersect", [lifted.wrapped], [lifted.moved(Location(Vector(*shift))).wrapped])
                # meeting its image in more than isolated points (build123d 0.14's _overlaps_wrapped): a strip
                # however thin has edges longer than the tolerance
                if any(edge.length > TOLERANCE for g in common for edge in _face_cls()(g).edges()):
                    raise ValueError("the shape would overlap itself wrapped around the face: it spans a whole turn "
                                     "or more where it is not sheared")
        pieces = [lifted]
        for a in wide:
            cut = []
            for piece in pieces:
                pb = piece.bounding_box()
                lo, hi = (pb.min.X, pb.max.X) if a == 0 else (pb.min.Y, pb.max.Y)
                for k in range(math.floor(lo / period), math.ceil(hi / period)):
                    corners = [(k * period, -1e3), ((k + 1) * period, -1e3), ((k + 1) * period, 1e3), (k * period, 1e3)]
                    if a == 1:
                        corners = [(y, x) for x, y in corners]
                    window = _face_cls()(Wire.make_polygon([(x, y, 0) for x, y in corners], close=True))
                    for g in kb_.faces_boolean("intersect", [piece.wrapped], [window.wrapped]):
                        part = _face_cls()(g)
                        if part.area > TOLERANCE:
                            shift = [0.0, 0.0, 0.0]
                            shift[a] = -k * period
                            cut.append(part.moved(Location(Vector(*shift))) if k else part)
            pieces = cut
        return pieces, False

    def _meets_itself(self, lifted: Face, a: int, period: float) -> bool:
        """Whether a uv-plane face goes once round along parameter a: about a period wide between its vertices,
        its two sides as near a period apart as share vertices on the surface, sharing some length once one is
        moved a period onto the other (build123d 0.14's UVFrame._whole_turns)

        Raises:
            ValueError: it goes once round, but its sides do not meet along their whole length
        """
        along = [v.X if a == 0 else v.Y for v in lifted.vertices()]
        low, high = min(along), max(along)
        width = high - low
        if abs(width - period) > period / 2:
            return False
        box = lifted.bounding_box()
        if (box.max.X - box.min.X if a == 0 else box.max.Y - box.min.Y) > width + 1e-6:
            return False
        # a period apart means on the surface: the sides' ends near enough to share vertices
        far = [v for v in lifted.vertices() if abs((v.X if a == 0 else v.Y) - high) < 1e-7]
        for v in far:
            here = Vector(self._S.value(v.X, v.Y))
            back = (v.X - (width - period), v.Y) if a == 0 else (v.X, v.Y - (width - period))
            if (Vector(self._S.value(*back)) - here).length >= 1e-6:
                return False

        def spans(value):
            out = []
            for e in lifted.edges():
                pts = [e.position_at(t) for t in (0.0, 0.5, 1.0)]
                if all(abs((p.X if a == 0 else p.Y) - value) < 1e-7 for p in pts):
                    c = [p.Y if a == 0 else p.X for p in (pts[0], pts[2])]
                    out.append((min(c), max(c)))
            return out

        def merged(items):
            out = []
            for lo, hi in sorted(items):
                if out and lo <= out[-1][1] + 1e-7:
                    out[-1] = (out[-1][0], max(out[-1][1], hi))
                else:
                    out.append((lo, hi))
            return out

        sides = spans(low), spans(high)
        if not any(min(h, oh) - max(l, ol) > TOLERANCE for l, h in sides[0] for ol, oh in sides[1]):
            return False
        one, other = merged(sides[0]), merged(sides[1])
        if len(one) != len(other) or any(abs(x[0] - y[0]) > 1e-6 or abs(x[1] - y[1]) > 1e-6 for x, y in zip(one, other)):
            raise ValueError("the shape goes once round the face but its two sides do not meet along their whole length")
        return True

    def _write_one(self, planar: Face, around: bool) -> ShapeList[Face]:
        """One face written, its edges whole: where it goes once round its sides are its seam edge, and
        cutting its edges at the surface's own seam line as well would leave arcs a hair long by a side a hair off
        that line, which the face build cannot keep; on a cone a closed edge across the seam as two halves (the kernel's booleans of faces on a cone
        go wrong with one)"""
        Face = _face_cls()
        ordered = [list(w.edges()) for w in [planar.outer_wire(), *planar.inner_wires()]]
        if self._S.kind == "cone" and not around:
            ordered = [[half for e in es for half in self._halves_across_seam(e)] for es in ordered]
        owner = [i for i, es in enumerate(ordered) for _ in es]
        edges, source = write(self._kf, [e for es in ordered for e in es], False)
        wires: list[list[Edge]] = [[] for _ in ordered]
        for edge, src in zip(edges, source):
            wires[owner[src]].append(edge)
        outer, inners = _in_order(wires[0]), [_in_order(es) for es in wires[1:]]
        target = self.face
        if self._S.kind == "plane":
            n = target.normal_at()
            node = kb_.make_face(outer._edge_nodes(), [w._edge_nodes() for w in inners], tuple(n))
            return ShapeList([Face(node)])
        from .two_d import _face_on_surface

        return ShapeList([self._on_target(Face(_face_on_surface(target, outer, inners)))])

    def _on_target(self, face: Face) -> Face:
        """A face the kernel built on (a patch of) the target's surface, facing as the target does and keeping
        the target surface's parameters (the kernel's patch has its seam turned out of the face's way)"""
        Face = _face_cls()
        target = self.face
        c = face._interior_point_raw()
        if face.normal_at(c).dot(target.normal_at(c)) < 0:
            face = face._flipped()
        if self._S.kind in ("cylinder", "cone", "sphere", "torus"):
            bf.set_attrs(face.wrapped.body, frame=(self._S.X, self._S.Y))
            face = Face(FaceNode(face.wrapped.body, face.wrapped.index))
        return face

    def _halves_across_seam(self, edge: Edge) -> list[Edge]:
        """A closed flat edge whose image crosses the surface's seam as two halves, any other edge as it is"""
        if (edge.position_at(0) - edge.position_at(1)).length > 1e-9 or len(write(self._kf, [edge], True)[0]) < 2:
            return [edge]
        return [edge.trim(0.0, 0.5), edge.trim(0.5, 1.0)]

    def punch(self, planar: Face) -> ShapeList[Face]:
        """The frame's face with a planar face's outline cut out of it - the outline added to it as a hole -
        then any islands (the outline's holes, written as faces)

        Raises:
            ValueError: the outline crosses the surface's seam
        """
        Face = _face_cls()
        if self._S.u_periodic or self._S.v_periodic:
            for e in planar.outer_wire().edges():
                if len(write(self._kf, [e], True)[0]) > 1:
                    raise ValueError("an outline crossing the face's seam cannot be punched")
        outline = Wire(write(self._kf, planar.outer_wire().order_edges(), False)[0])
        target = self.face
        if self._S.kind == "plane":
            loops = [target.outer_wire(), *target.inner_wires(), outline]
            node = kb_.make_face(loops[0]._edge_nodes(), [w._edge_nodes() for w in loops[1:]], tuple(target.normal_at()))
            punched = Face(node)
        else:
            from .two_d import _face_on_surface

            try:
                node = _face_on_surface(target, target.outer_wire(), [*target.inner_wires(), outline])
            except ValueError:
                raise RuntimeError("could not build the punched face") from None
            punched = self._on_target(Face(node))
        islands = [self.write_face(Face(w))[0] for w in planar.inner_wires()]
        return ShapeList([punched, *islands])


# ---------------------------------------------------------------------------
# maps for each kind of surface (the kernel's, by name)
# ---------------------------------------------------------------------------


def _affine_map(face: Face, location: Location) -> Matrix:
    """The flat-to-uv map of a plane or cylinder as a Matrix: the exact unrolling everywhere"""
    kf = frame_at(face, location)
    if kf.kind != "affine":
        raise ValueError("only a plane or a cylinder unrolls by an affine map")
    return _from6(kf.matrix)


def _cone_inverse_map(face: Face, location: Location) -> PointMap:
    """:func:`_cone_map` run backwards: (u, v) to the flat (x, y) of the frame at a location. u is taken as
    given, so parameters a period apart land a sector apart, as successive turns of the cone rolled along the
    plane do"""
    return _inverse_map(frame_at(face, location))


def _sphere_map(face: Face, location: Location) -> PointMap:
    """Azimuthal equidistant projection about the location"""
    return _point_map(frame_at(face, location))


def _geodesic_map(face: Face, location: Location, tolerance: float) -> PointMap:
    """The exponential map of a surface about the frame's origin: a flat point at bearing b and distance d
    lands d along the geodesic leaving the origin at bearing b (integrated by the kernel)"""
    return _point_map(frame_at(face, location, tolerance, exponential=True))

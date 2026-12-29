"""
build123d topology

name: two_d.py
by:   Gumyr (upstream); faber backend rewrite of the kernel-facing parts

desc:
    Face and Shell. A Face is face ``index`` of a kernel body (a faber Part / Sheet); a free-standing face
    is a one-face sheet made by the active kernel from its boundary loops. Surface parameters, normals and
    UV bounds are evaluated in topology/_bridge_faces.py from the kernel's neutral surface description; 2D
    booleans of coplanar faces are done exactly on thin slabs (topology/_bridge.faces_boolean); other
    surface work (filling, ruled / swept / revolved / lofted sheets, sewing, offsets, imprinting) goes to
    the kernel (ICadKernel).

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
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, overload

from typing_extensions import deprecated

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError

from build123d._knodes import CompoundNode, EdgeNode, FaceNode, Node, ShellNode, SolidNode, WireNode
from build123d.build_enums import (
    CenterOf,
    ContinuityLevel,
    Convexity,
    GeomType,
    Hit,
    Keep,
    Kind,
    Select,
    Transition,
    Unit,
)
from build123d.geometry import (
    TOLERANCE,
    Axis,
    Color,
    Location,
    OrientedBoundBox,
    Plane,
    Vector,
    VectorLike,
)

from . import _bridge as kb_
from mechfaber_cad_kernel.errors import EMPTY as _EMPTY
from . import _bridge_curves as _bc
from . import _bridge_faces as bf
from . import _kgeom as kg
from .history import ShapeHistory
from .one_d import Edge, Mixin1D, Wire, topo_explore_connected_faces
from .shape_core import _CLS, Shape, ShapeList, SkipClean, _leaves
from .zero_d import Vertex

_SURF = {
    "plane": GeomType.PLANE,
    "cylinder": GeomType.CYLINDER,
    "cone": GeomType.CONE,
    "sphere": GeomType.SPHERE,
    "torus": GeomType.TORUS,
    "bspline": GeomType.BSPLINE,
}


def _sheet_node(body: Any) -> Node:
    """A kernel shape made from curves or faces, as the node of what it is: one face, a shell or a solid"""
    if kg.is_solid(body):
        return SolidNode(kb_.Part(body))
    S = kb_.Sheet(body)
    if len(S._faces) == 1:
        return FaceNode(S, 0)
    return ShellNode(S)


def _curve_data(shape: Shape) -> list:
    """The kernel curve pieces of an Edge / Wire / Curve, in order"""
    pieces: list = []
    for e in shape.edges() if not isinstance(shape, Edge) else [shape]:
        pieces.extend(e.wrapped.pieces)
    return [(k, list(v)) for k, v in pieces]


def _wire_data(shape: Shape) -> list:
    if isinstance(shape, Wire):
        return list(shape._curve().data())
    if isinstance(shape, Edge):
        return list(kb_.curve(shape.wrapped).data())
    w = Wire(shape.edges())
    return list(w._curve().data())


def _kernel(op: str, fn, *args):
    try:
        return fn(*args)
    except KernelError as e:
        raise kb_.refused(op, e) from None


class Mixin2D(Shape):
    """Additional methods to add to Face and Shell class"""

    @property
    def _dim(self) -> int:
        return 2

    @classmethod
    def extrude(cls, obj: Shape, direction: VectorLike):
        return NotImplemented

    # ---- operators ----

    def __add__(self, other):
        """fuse shape to face/shell operator +: sewn into one Shell when a Shell is involved"""
        summands = Shape._operands(other)
        if not summands:
            return self
        if not isinstance(self, Shell) and not any(isinstance(s, Shell) for s in summands):
            return super().__add__(other)
        if not all(s._dim == 2 for s in summands):
            raise ValueError("Only shapes with the same dimension can be added")
        own = list(self.faces())
        brought = [f for s in summands for f in s.faces()]
        faces = own + brought
        try:
            if len(faces) == 1:
                result = Shell(faces[0])
            else:
                result = Shell._sewn(faces, TOLERANCE, require_one=True)
        except (TypeError, ValueError, RuntimeError, kb_.BackendError) as exc:
            raise ValueError(
                "Unable to sew faces into a single connected Shell - faces must "
                "meet along shared edges, with at most two faces on an edge"
            ) from exc
        result._made_by(ShapeHistory().with_inputs([f.wrapped for f in own], [f.wrapped for f in brought]))
        self.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result

    def __neg__(self):
        """Reverse normal operator -"""
        if self.is_empty:
            raise ValueError("Invalid Shape")
        faces = [f._flipped() for f in self.faces()]
        if isinstance(self, Face):
            out = faces[0]
        else:
            out = type(self)(CompoundNode([f.wrapped for f in faces]))
        self.copy_attributes_to(out, ["wrapped", "_NodeMixin__children"])
        out.topo_parent = None
        return out

    def offset(self, amount: float):
        """Offset a Face or Shell along its own surface normals"""
        if amount == 0:
            return copy.deepcopy(self)
        faces = self.faces()
        if isinstance(self, Face):
            body = kb_.face_sheet(self.wrapped)._shape
        else:
            body = _sew_bodies([kb_.face_sheet(f.wrapped)._shape for f in faces], TOLERANCE)[0]
        if len(faces) == 1 and faces[0]._reversed_flag():
            amount = -amount
        try:
            out = kb_.NK_native().offset_sheet(kb_.NK(), body, float(amount)).shape
        except KernelError as e:
            # an offset that leaves nothing collapsed the face (an analytic cylinder offset by its radius)
            if e.code == _EMPTY:
                raise ValueError(f"Offsetting by {amount} collapsed the {type(self).__name__} onto itself") from None
            raise ValueError(f"Unable to offset {type(self).__name__} by {amount}: {e}") from None
        node = _sheet_node(out)
        result = Face(node) if isinstance(node, FaceNode) and isinstance(self, Face) else Shell(node)
        if isinstance(self, Face) and len(result.faces()) == 1:
            result = result.faces()[0]
        if result.area <= TOLERANCE:
            raise ValueError(f"Offsetting by {amount} collapsed the {type(self).__name__} onto itself")
        self.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result

    @property
    def is_valid(self) -> bool:
        """The kernel's validity check of the faces' sheets (an open sheet is not expected to close)"""
        if self.is_empty:
            return True
        for leaf in _leaves(self.wrapped):
            if leaf.kind == "face":
                body = kb_.face_sheet(leaf)._shape
            elif leaf.kind in ("shell", "solid"):
                body = leaf.body._shape
            else:
                continue
            try:
                if kb_.NK_native().check_valid(kb_.NK(), body) is not None:
                    return False
            except KernelError as e:
                raise kb_.refused("check", e) from None
        return True

    def find_intersection_points(self, other: Axis, tolerance: float = TOLERANCE) -> list[tuple[Vector, Vector]]:
        """Point and normal of each intersection of an axis with the faces, ordered along the axis"""
        if self.is_empty:
            return []
        hits = []
        o, d = Vector(other.position), Vector(other.direction).normalized()
        for f in self.faces():
            body = kb_.face_sheet(f.wrapped)._shape
            try:
                off, _, pts, dist = kb_.NK_native().ray_hits(kb_.NK(), body, [tuple(o), tuple(o)],
                                                             [tuple(d), tuple(-d)])
            except KernelError as e:
                raise kb_.refused("ray", e) from None
            pts = pts.tolist()
            for k in range(off[1]):
                hits.append((dist[k], Vector(pts[k]), f))
            for k in range(off[1], off[2]):
                hits.append((-dist[k], Vector(pts[k]), f))
        hits.sort(key=lambda x: x[0])
        out: list[tuple[Vector, Vector]] = []
        for _, p, f in hits:
            if any((p - q).length < tolerance for q, _ in out):
                continue
            out.append((p, f.normal_at(p)))
        return out

    def split_by_perimeter(self, perimeter: Edge | Wire, keep: Keep = Keep.INSIDE):
        """Divide the faces into those within a closed perimeter lying on them and those outside"""
        if keep not in {Keep.INSIDE, Keep.OUTSIDE, Keep.BOTH}:
            raise ValueError("keep must be one of Keep.INSIDE, Keep.OUTSIDE, or Keep.BOTH")
        if not perimeter.is_closed:
            raise ValueError("perimeter must be a closed Wire or Edge")
        data = _wire_data(perimeter)
        # as upstream's BRepFeat_SplitShape: the pieces on the perimeter's left (a piece whose loops run
        # along the perimeter as it runs: a face lies left of its loops about its normal) and those on
        # its right; the side whose edges add up nearer the perimeter's length is the inside. A piece
        # the perimeter does not bound is with the side of the face it came from (the right).
        wire = perimeter if isinstance(perimeter, Wire) else Wire([perimeter])
        lefts: list[Face] = []
        rights: list[Face] = []
        for f in self.faces():
            pieces = f._imprinted(data)
            if len(pieces) < 2:
                rights.append(f)
                continue
            for piece in pieces:
                along = 0.0
                for lp in kb_.face_loops(piece.wrapped):
                    for node in lp:
                        e = Edge(node)
                        if not _on_curve(e, data):
                            continue
                        a, b = e.position_at(0.45), e.position_at(0.55)
                        m = e.position_at(0.5)
                        along += (b - a).dot(wire.tangent_at(wire.param_at_point(m))) * e.length
                (lefts if along > 0 else rights).append(piece)

        def process(sides):
            if not sides:
                return Face()
            if len(sides) == 1:
                return sides[0]
            try:
                return Shell._sewn(sides, TOLERANCE, require_one=True)
            except (ValueError, kb_.BackendError):
                return ShapeList(sides)

        left, right = process(lefts), process(rights)
        length = wire.length
        sides_length = [sum(e.length for e in side.edges()) if side else 0.0 for side in (left, right)]
        left_inside = abs(length - sides_length[0]) < abs(length - sides_length[1])
        a, b = (left, right) if left_inside else (right, left)
        if keep == Keep.BOTH:
            return a, b
        return a if keep == Keep.INSIDE else b

    def drawing_view(self, viewpoint: VectorLike, up: VectorLike = (0, 0, 1), look_at: VectorLike | None = None,
                     focus: float | None = None):
        """The line drawing of this shape as seen from a viewpoint (Mixin1D.drawing_view)"""
        return Mixin1D.drawing_view(self, viewpoint, up, look_at, focus)

    @deprecated("project_to_viewport is deprecated; use drawing_view instead.")
    def project_to_viewport(self, viewport_origin: VectorLike, viewport_up: VectorLike = (0, 0, 1),
                            look_at: VectorLike | None = None, focus: float | None = None):
        """project_to_viewport (deprecated: use drawing_view)"""
        return self.drawing_view(viewport_origin, viewport_up, look_at, focus)

    def split(self, tool, keep=Keep.TOP):
        """Split by a Plane (or planar Face): kernel split of the faces' sheet"""
        if isinstance(tool, Plane) or (isinstance(tool, Face) and tool.is_planar):
            plane = tool if isinstance(tool, Plane) else Plane(tool)
            return self._split_by_plane(plane, keep, None if isinstance(tool, Plane) else tool)
        return super().split(tool, keep)

    def _split_by_plane(self, plane: Plane, keep: Keep, tool_face: Face | None = None):
        tops: list[Face] = []
        bottoms: list[Face] = []
        n = Vector(plane.z_dir)
        for f in self.faces():
            body = kb_.face_sheet(f.wrapped)._shape
            try:
                if tool_face is not None:
                    # a face as the tool cuts only as far as it reaches (upstream's splitter)
                    pieces = _native.split_sheet_by(kb_.NK(), body, kb_.face_sheet(tool_face.wrapped)._shape)
                else:
                    bb = f.bounding_box()
                    ext = 4.0 * (bb.diagonal + (Vector(bb.center()) - Vector(plane.origin)).length + 1.0)
                    pieces = _native.split_sheet_plane(kb_.NK(), body, tuple(plane.origin), tuple(n), ext)
            except KernelError as e:
                raise kb_.refused("split", e) from None
            for r, sides in pieces:
                S = kb_.Sheet(r.shape)
                for i, side in enumerate(sides):
                    if S._faces[i].area <= 1e-12:
                        continue
                    face = Face(FaceNode(S, i))
                    if f._reversed_flag():
                        face = face._flipped()
                    (tops if side > 0 else bottoms).append(face)
        top2, bot2 = tops, bottoms

        def pack(fs):
            if not fs:
                return None
            if isinstance(self, Face):
                return fs[0] if len(fs) == 1 else ShapeList(fs)
            # a shell's pieces on one side: a shell per connected region (the kernel's sew_regions, not
            # cleaned: the pieces stay the split's), as upstream
            from ._split import _join_faces

            shells = [Shell(Face(n)) if n.kind == "face" else Shell(n) for n in _join_faces([f.wrapped for f in fs])]
            for s in shells:  # the shell's attributes reach the pieces (upstream's _pieces)
                self.copy_attributes_to(s, ["wrapped", "_NodeMixin__children"])
            return shells[0] if len(shells) == 1 else ShapeList(shells)

        t, b = pack(top2), pack(bot2)
        if keep == Keep.TOP:
            return t
        if keep == Keep.BOTTOM:
            return b
        if keep == Keep.BOTH:
            return t, b
        # Keep.ALL: every piece, always a list (upstream)
        every = pack(top2 + bot2)
        if every is None:
            return ShapeList()
        return every if isinstance(every, list) else ShapeList([every])

    def _bool(self, op: str, others):
        """Booleans of faces: coplanar faces exactly on slabs; anything else on the faces' sheets"""
        others = [o for o in others if o is not None and not o.is_empty]
        if any(o._dim == 3 for o in others) and not self.is_empty:
            return _sheet_bool(self, op, others)
        try:
            return super()._bool(op, others)
        except NotImplementedError:
            pass
        if self.is_empty:
            return Shape._zero_of(self, *others)
        return _sheet_bool(self, op, others)


def _sew_topods_faces(nodes: list) -> Node:
    """Faces sewn together by the kernel: the node of the result (a face, a shell or a solid)"""
    bodies = [kb_.face_sheet(n)._shape for n in nodes]
    if len(bodies) == 1:
        return nodes[0]
    body, closed = _sew_bodies(bodies, TOLERANCE)
    out = kb_.Part(body) if closed else kb_.Sheet(body)
    # the faces and edges the sew leaves as they were are the inputs' own (topology/_topods.py kept_map)
    out._cache["b3d_place_operands"] = list(nodes)
    out._cache["b3d_place_faces"] = True
    return SolidNode(out) if closed else ShellNode(out)


def _sew_bodies(bodies: list, tol: float):
    """(ICadKernel shape, closed) of shapes sewn together"""
    if len(bodies) == 1:
        return bodies[0], bodies[0].counts()["solids"] > 0
    try:
        return kb_.NK().sew(bodies, float(tol))
    except KernelError as e:
        raise kb_.refused("sew", e) from None


def _sheet_bool(self: Shape, op: str, others: list[Shape]) -> Shape:
    """A boolean of a face / shell with another shape, done by the kernel on sheets"""
    from .shape_core import _result

    a_bodies = [kb_.face_sheet(f.wrapped)._shape for f in self.faces()]
    b_bodies = []
    for o in others:
        for leaf in _leaves(o.wrapped):
            if leaf.kind in ("solid", "shell"):
                b_bodies.append(leaf.body._shape)
            elif leaf.kind == "face":
                b_bodies.append(kb_.face_sheet(leaf)._shape)
            else:
                raise kb_.unsupported(f"{op} of a face with an edge or vertex")
    faces: list = []
    kop = {"fuse": "fuse", "cut": "cut", "intersect": "common"}[op]
    K = kb_.NK()
    if op == "fuse":
        bodies = a_bodies + b_bodies
        S = kb_.Sheet(_kernel("fuse", K.boolean, "fuse", bodies[0], bodies[1:]).shape)
        faces = [Face(FaceNode(S, i)) for i in range(len(S._faces))]
        return _result(self, faces, 2)
    for a in a_bodies:
        try:
            r = K.boolean(kop, a, b_bodies).shape
        except KernelError as e:
            if e.code == _EMPTY:
                continue
            raise kb_.refused(op, e) from None
        S = kb_.Sheet(r)
        faces.extend(Face(FaceNode(S, i)) for i in range(len(S._faces)))
    return _result(self, faces, 2)


def _on_curve(edge: Edge, data: list, tol: float = 1e-5) -> bool:
    """Does the edge lie on the curve (its quarter points within tol of it; the kernel's distances)?"""
    pts = [tuple(edge.position_at(t)) for t in (0.25, 0.5, 0.75)]
    d = kb_.NK().distances(("curves", [[(k, list(v)) for k, v in data]]), pts)
    return bool((d <= tol).all())


class Face(Mixin2D):
    """A bounded surface"""

    order = 2.0
    build123d_type = "Face"

    def __init__(self, *args: Any, **kwargs: Any):
        unknown = set(kwargs) - {"outer_wire", "inner_wires", "obj", "label", "color", "parent", "surface"}
        if unknown:
            raise ValueError(f"Unexpected argument(s) {', '.join(sorted(unknown))}")
        outer_wire = kwargs.get("outer_wire")
        inner_wires = kwargs.get("inner_wires")
        obj = kwargs.get("obj")
        label = kwargs.get("label", "")
        color = kwargs.get("color")
        parent = kwargs.get("parent")
        surface = kwargs.get("surface")
        if args:
            a0 = args[0]
            rest = list(args[1:])
            if isinstance(a0, Plane):
                obj = a0
            elif isinstance(a0, Node):
                obj = a0
            elif isinstance(a0, Wire):
                outer_wire = a0
                if rest and (rest[0] is None or isinstance(rest[0], Iterable)) and not isinstance(rest[0], str):
                    inner_wires = rest.pop(0)
            elif isinstance(a0, Edge):
                outer_wire = Wire([a0])
            elif isinstance(a0, Shape):
                obj = a0.wrapped
            if rest:
                label = rest.pop(0)
            if rest:
                color = rest.pop(0)
            if rest:
                parent = rest.pop(0)
            if rest and isinstance(a0, Wire):
                surface = rest.pop(0)
        if isinstance(obj, Plane):
            obj = _plane_face(obj, 2.0e4, 2.0e4)
        if outer_wire is not None:
            inners = list(inner_wires) if inner_wires is not None else []
            if any(not w.is_closed for w in [outer_wire] + inners):
                raise ValueError("Face can only be created with closed wires")
            if surface is None:
                try:
                    # on the plane the outer wire's edges were all made on, if they were (upstream's
                    # BRepLib_FindSurface takes the surface they share), else the one they span
                    outer_nodes = outer_wire._edge_nodes()
                    obj = kb_.make_face(outer_nodes, [w._edge_nodes() for w in inners],
                                        _bc.shared_plane(outer_nodes))
                except kb_.BackendError as e:
                    raise ValueError(f"Unable to build a face from the wires: {e}") from None
                bf.set_attrs(obj.body, normal=kb_.surface_normal(obj))
                _check_holes_inside(obj, inners)
            else:
                if surface.is_empty:
                    raise ValueError("Can't build a face on an empty surface")
                obj = _face_on_surface(surface, outer_wire, inners)
        if isinstance(obj, CompoundNode):
            leaves = _leaves(obj)
            if len(leaves) == 1 and leaves[0].kind == "face":
                obj = leaves[0]
        super().__init__(obj, label, color, parent)
        self.created_on: Plane | None = None

    # ---- queries ----

    def _rec(self):
        return kb_.face_rec(self.wrapped)

    def _surf(self) -> bf.Surf:
        return bf.surf(self.wrapped)

    def _reversed_flag(self) -> bool:
        P = self.wrapped.body
        return len(P._faces) == 1 and bf.get_attrs(P)[1]

    @property
    def geom_type(self) -> GeomType:
        if self.is_empty:
            return GeomType.OTHER
        kind = self._rec().kind
        if kind == "bspline":
            ex = bf.extrusion_of(self.wrapped, recorded_only=True)
            if ex is not None:
                return GeomType.EXTRUSION if ex[0] == "E" else GeomType.REVOLUTION
        return _SURF.get(kind, GeomType.OTHER)

    @property
    def area(self) -> float:
        if self.is_empty:
            return 0.0
        return kb_.face_props(self.wrapped)[0]

    @property
    def is_planar(self) -> Plane | None:
        """The face's plane when it is planar (whatever its geom_type), else None"""
        if self.is_empty or self._rec().kind != "plane":
            return None
        return Plane(origin=self.center(), z_dir=self.normal_at(self.center()))

    @property
    def volume(self) -> float:
        return 0.0

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        del mass_unit, length_unit
        return 0.0

    @property
    def axis_of_rotation(self) -> Axis | None:
        if self.is_empty:
            return None
        fr = bf.frame_of(self.wrapped)
        if fr is not None and fr[0] == "A":
            return Axis(fr[1], fr[2])
        S = self._surf()
        if S.kind in ("cylinder", "cone", "sphere", "torus"):
            return Axis(S.O, S.Z)
        r = self._rec()
        if r.kind in ("cylinder", "cone") and r.axis is not None:
            # a B-spline the kernel recognises as a cylinder or cone (an extruded arc): its axis
            return Axis(r.axis_point, r.axis)
        ex = bf.extrusion_of(self.wrapped)
        if ex is not None and ex[0] == "R":
            return Axis(ex[1], ex[2])
        return None

    @property
    def extrusion_direction(self) -> Vector | None:
        """The direction of a surface of linear extrusion (none here: the kernel reports no such surfaces)"""
        if self.is_empty:
            return None
        ex = bf.extrusion_of(self.wrapped)
        return Vector(ex[1]) if ex is not None and ex[0] == "E" else None

    @property
    def radius(self) -> float | None:
        if self.is_empty:
            return None
        r = self._rec()
        if r.kind in ("cylinder", "sphere"):
            S = self._surf()
            if S.kind in ("cylinder", "sphere"):
                return S.r
            return r.radius if r.radius is not None else r.key.radius
        return None

    @property
    def radii(self) -> tuple[float, float] | None:
        if self.is_empty:
            return None
        if self._rec().kind == "torus":
            S = self._surf()
            return S.R, S.r
        return None

    @property
    def semi_angle(self) -> float | None:
        if self.is_empty:
            return None
        if self._rec().kind == "cone":
            S = self._surf()
            return math.degrees(S.a) if S.kind == "cone" else math.degrees(self._rec().key.extra)
        return None

    @property
    def seams(self) -> ShapeList[Edge]:
        """The seam edges of this face (edges the face uses twice)"""
        if self.is_empty:
            return ShapeList()
        P = self.wrapped.body
        loops = P._loops()[self.wrapped.index]
        count: dict[int, int] = {}
        for lp in loops:
            for ei, _ in lp:
                count[ei] = count.get(ei, 0) + 1
        out = []
        seen = set()
        for e in self.edges():
            src = e.wrapped.src
            if src is not None and count.get(src[1], 0) >= 2 and src[1] not in seen:
                seen.add(src[1])
                out.append(e)
        return ShapeList(out)

    @property
    def length(self) -> float | None:
        if self.is_empty:
            return None
        if self.is_planar:
            return self._planar_extent(0)
        if self.geom_type == GeomType.CYLINDER and self._surf().kind == "cylinder":
            u0, u1, v0, v1 = self._uv_bounds()
            return v1 - v0
        return None

    def _planar_extent(self, axis: int) -> float:
        S = self._surf()
        d = Vector(S.X if axis == 0 else S.Y) if S.kind == "plane" else \
            (Plane(self).x_dir if axis == 0 else Plane(self).y_dir)
        vals = [Vector(v).dot(d) for v in self.vertices()]
        return max(vals) - min(vals)

    @property
    def width(self) -> float | None:
        if self.is_empty:
            return None
        if self.is_planar:
            return self._planar_extent(1)
        if self.geom_type == GeomType.CYLINDER and self._surf().kind == "cylinder":
            u0, u1, v0, v1 = self._uv_bounds()
            return (u1 - u0) * self._surf().r
        return None

    @property
    def geometry(self) -> str | None:
        """geometry of planar face: POLYGON / RECTANGLE / SQUARE or None"""
        if self.is_empty:
            return None
        result = None
        if self.is_planar:
            flat: Face = Plane(self).to_local_coords(self)
            fe = flat.edges()
            if all(e.geom_type == GeomType.LINE for e in fe):
                result = "POLYGON"
                if len(fe) == 4:
                    pairs = []
                    for vertex in flat.vertices():
                        pairs.append([e for e in fe if any((Vector(vertex) - Vector(w)).length < 1e-7
                                                           for w in e.vertices())])
                    dirs = [[e.tangent_at(0) for e in pair] for pair in pairs]
                    if all(len(d) == 2 and abs(d[0].get_angle(d[1]) - 90) < 1e-6 for d in dirs):
                        result = "RECTANGLE"
                        lens = sorted(e.length for e in fe)
                        if abs(lens[0] - lens[-1]) < 1e-7:
                            result = "SQUARE"
        return result

    @property
    def is_circular_convex(self) -> bool:
        return self.convexity == Convexity.CONVEX

    @property
    def is_circular_concave(self) -> bool:
        return self.convexity == Convexity.CONCAVE

    @property
    def area_without_holes(self) -> float:
        if self.is_empty:
            return 0.0
        return self.without_holes().area

    @property
    def axes_of_symmetry(self) -> list[Axis]:
        """The axes of symmetry of a planar face (upstream's split / mirror / intersect test)"""
        if self.is_empty:
            raise ValueError("Can't determine axes_of_symmetry of empty face")
        if not self.is_planar:
            raise ValueError("axes_of_symmetry only supports for planar faces")
        cog = self.center()
        normal = self.normal_at()
        inner = self.inner_wires()
        if inner:
            hole_faces = [Face(w) for w in inner]
            hc = Face.combined_center(hole_faces)
            if abs(hc - cog) > TOLERANCE:
                cross_dirs = [(hc - cog).normalized()]
            else:
                cross_dirs = [(f.center() - cog).normalized() for f in hole_faces]
        else:
            curved = self.outer_wire().edges().filter_by(GeomType.LINE, reverse=True)
            shape_edges = self.outer_wire().edges()
            if curved:
                obb = OrientedBoundBox(self)
                corners = obb.corners
                obb_edges = ShapeList([Edge.make_line(corners[i], corners[(i + 1) % 4]) for i in range(4)])
                mids = [e @ p for e in shape_edges + obb_edges for p in [0.0, 0.5, 1.0]]
            else:
                mids = [e @ p for e in shape_edges for p in [0.0, 0.5, 1.0]]
            cross_dirs = [(m - cog).normalized() for m in mids if (m - cog).length > TOLERANCE]
        dirs: list[Vector] = []
        tried: list[Vector] = []
        for cd in cross_dirs:
            if any(abs(abs(cd.dot(t)) - 1) < 1e-9 for t in tried):
                if any(cd.dot(t) > 1 - 1e-9 for t in tried):
                    continue
            tried.append(cd)
            split_plane = Plane(origin=cog, x_dir=cd, z_dir=cd.cross(normal))
            # a failed split is raised, as upstream (never read as "not an axis")
            top, bottom = self.split(split_plane, keep=Keep.BOTH)
            if type(top) != type(bottom) or not top or not bottom:  # noqa: E721
                continue
            tl = ShapeList(top if isinstance(top, list) else [top])
            bl = ShapeList(bottom if isinstance(bottom, list) else [bottom])
            if len(tl) != len(bl):
                continue
            bl = bl.sort_by(Axis(cog, cd))
            fl = ShapeList(f.mirror(split_plane) for f in tl).sort_by(Axis(cog, cd))
            barea = sum(f.area for f in bl)
            iarea = 0.0
            for ff, bf_ in zip(fl, bl):
                if abs(ff.area - bf_.area) > 1e-5 * max(1.0, bf_.area):
                    iarea = -1.0
                    break
                inter = ff.intersect(bf_)
                if not inter:
                    iarea = -1.0
                    break
                iarea += sum(f.area for f in ShapeList(inter).faces())
            if iarea < 0:
                continue
            if abs(iarea - barea) < max(TOLERANCE, 1e-6 * barea):
                if not any(d.dot(cd) < -1 + TOLERANCE or d.dot(cd) > 1 - TOLERANCE for d in dirs):
                    dirs.append(cd)
        return [Axis(cog, d) for d in dirs]

    # ---- parameters ----

    def _uv_bounds(self) -> tuple[float, float, float, float]:
        self._needs_geometry("surface")
        return bf.uv_bounds(self.wrapped)

    def _uv(self, u: float, v: float) -> tuple[float, float]:
        u0, u1, v0, v1 = self._uv_bounds()
        return u0 + u * (u1 - u0), v0 + v * (v1 - v0)

    def position_at(self, u: float, v: float) -> Vector:
        """The point at normalized surface parameters (0..1 over the face's UV bounds)"""
        self._needs_geometry("position")
        return Vector(self._surf().value(*self._uv(u, v)))

    def derivative_at(self, u: float, v: float, u_order: int, v_order: int, normalize: bool = True) -> Vector:
        if self.is_empty:
            raise ValueError("Can't find derivative on empty face")
        if u_order < 0 or v_order < 0 or u_order + v_order == 0:
            raise ValueError("orders must not be negative and must not both be zero")
        scale = 1.0
        if normalize:
            u0, u1, v0, v1 = self._uv_bounds()
            u, v = u0 + u * (u1 - u0), v0 + v * (v1 - v0)
            scale = (u1 - u0) ** u_order * (v1 - v0) ** v_order
        return Vector(self._surf().dn(u, v, u_order, v_order)) * scale

    def param_at_point(self, point: VectorLike, normalize: bool = True) -> tuple[float, float]:
        if self.is_empty:
            raise ValueError("Can't find param on empty face")
        p = Vector(point)
        u, v, gap = bf.param_of(self.wrapped, tuple(p))
        if gap > TOLERANCE:
            raise ValueError(f"point ({p}) is {gap} from the face's surface")
        if normalize:
            u0, u1, v0, v1 = self._uv_bounds()
            u = (u - u0) / (u1 - u0)
            v = (v - v0) / (v1 - v0)
        return u, v

    def _parse_uv(self, args, kwargs, allowed):
        surface_point, u, v = None, -1.0, -1.0
        if args:
            if isinstance(args[0], (Vector, Sequence, Vertex)) and not isinstance(args[0], str):
                surface_point = args[0]
            elif isinstance(args[0], (int, float)):
                u = args[0]
            if len(args) == 2 and isinstance(args[1], (int, float)):
                v = args[1]
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"Unexpected argument(s) {', '.join(sorted(unknown))}")
        surface_point = kwargs.get("surface_point", surface_point)
        u = kwargs.get("u", u)
        v = kwargs.get("v", v)
        if surface_point is None and u < 0 and v < 0:
            u, v = 0.5, 0.5
        elif surface_point is None and (u < 0 or v < 0):
            raise ValueError("Both u & v values must be specified")
        if surface_point is None:
            return self._uv(u, v)
        uu, vv, _ = bf.param_of(self.wrapped, tuple(Vector(surface_point)))
        return uu, vv

    def normal_at(self, *args, **kwargs) -> Vector:
        """The outward normal at normalized (u, v), at (near) a surface point, or at the centre"""
        self._needs_geometry("normal")
        if not args and not kwargs and self._rec().kind == "plane":
            n = Vector(kb_.surface_normal(self.wrapped))
            return n
        u, v = self._parse_uv(args, kwargs, {"surface_point", "u", "v"})
        return Vector(self._surf().normal(u, v))

    def location_at(self, *args, **kwargs) -> Location:
        self._needs_geometry("location")
        x_dir = kwargs.pop("x_dir", None)
        u, v = self._parse_uv(args, kwargs, {"surface_point", "u", "v"})
        S = self._surf()
        p, su, sv = S.d1(u, v)
        z = Vector(S.normal(u, v))
        x = Vector(x_dir).normalized() if x_dir is not None else Vector(su).normalized()
        if x.length < 1e-12 or abs(x.dot(z)) > 1 - 1e-9:
            # an x direction along the normal: the u direction stands in for it
            x = Vector(su).normalized() if Vector(su).length > 1e-12 else Vector(sv).normalized()
            if abs(x.dot(z)) > 1 - 1e-9:
                x = Vector(sv).normalized()
        return Location(Plane(origin=Vector(p), x_dir=x, z_dir=z))

    def center(self, center_of: CenterOf = CenterOf.GEOMETRY) -> Vector:
        self._needs_geometry("center")
        if center_of == CenterOf.BOUNDING_BOX:
            return self.bounding_box().center()
        if center_of == CenterOf.MASS or self._rec().kind == "plane":
            return Vector(kb_.face_props(self.wrapped)[1])
        return self.position_at(0.5, 0.5)

    @property
    def center_location(self) -> Location:
        self._needs_geometry("center")
        origin = self.position_at(0.5, 0.5)
        return Plane(origin, z_dir=self.normal_at(origin)).location

    def is_inside(self, *args, **kwargs) -> bool:
        """Point (or normalized (u, v)) on the face's material, the boundary included"""
        point = kwargs.get("point")
        u = kwargs.get("u")
        v = kwargs.get("v")
        tol = kwargs.get("tolerance", 1.0e-6)
        pos = list(args)
        if pos and isinstance(pos[0], (int, float)):
            u, v = pos[0], pos[1]
            pos = pos[2:]
        elif pos:
            point = pos.pop(0)
        if pos:
            tol = pos[0]
        if point is None:
            if u is None or v is None:
                raise ValueError("Either a point or both u and v must be provided")
            point = self.position_at(u, v)
        return bf.point_on_face(self.wrapped, tuple(Vector(point)), max(tol, 1e-7))

    def interior_point(self) -> Vector:
        """A point on the face's material (the parametric centre when that is on the face)"""
        self._needs_geometry("interior point")
        if self.is_inside(0.5, 0.5):
            return self.position_at(0.5, 0.5)
        p = self._interior_point_raw()
        if not self.is_inside(p, 1e-6):
            raise RuntimeError("the face has no interior")
        return p

    def _interior_point_raw(self) -> Vector:
        """A point on the face: along lines across its parameter range, the middle of the longest inside run"""
        node = self.wrapped
        try:
            return Vector(kb_.NK_native().face_interior_point(kb_.NK(), node.body._shape, int(node.index),
                                                              self._surf().definition, self._uv_bounds()))
        except KernelError as e:
            raise kb_.refused("interior point", e) from None

    def is_coplanar(self, plane: Plane) -> bool:
        if self.is_empty or not self.is_planar:
            return False
        n = self.normal_at()
        p = self.position_at(0, 0)
        return plane.contains(p) and 1 - abs(plane.z_dir.dot(n)) < TOLERANCE

    # ---- topology ----

    def outer_wire(self) -> Wire:
        self._needs_geometry("outer wire")
        w = Wire(kb_.face_wire_nodes(self.wrapped)[0])
        w._extracted_from(self)
        return w

    def inner_wires(self) -> ShapeList[Wire]:
        if self.is_empty:
            return ShapeList()
        out = []
        for wn in kb_.face_wire_nodes(self.wrapped)[1:]:
            w = Wire(wn)
            w._extracted_from(self)
            out.append(w)
        return ShapeList(out)

    def wire(self) -> Wire:
        ws = self.wires()
        if len(ws) != 1:
            raise ValueError(f"Expected exactly one wire, found {len(ws)}")
        return ws[0]

    def without_holes(self) -> Face:
        if self.is_empty:
            raise ValueError("Cannot remove holes from an empty face")
        loops = kb_.face_loops(self.wrapped)
        if len(loops) == 1:
            return self
        if self._rec().kind == "plane":
            out = Face(kb_.make_face(loops[0], [], tuple(self.normal_at())))
        else:
            out = Face._on_surface_of(self, loops[0], [])
        self.copy_attributes_to(out, ["wrapped", "_NodeMixin__children"])
        return out

    def make_holes(self, interior_wires: list[Wire]) -> Face:
        """Make holes in the face from wires lying on it, entirely inside it"""
        wires = list(interior_wires)
        if not wires:
            return self
        if self._rec().kind == "plane":
            loops = kb_.face_loops(self.wrapped)
            try:
                return Face(kb_.make_face(loops[0], loops[1:] + [w._edge_nodes() for w in wires],
                                          tuple(self.normal_at())))
            except kb_.BackendError as e:
                raise RuntimeError(f"Error adding interior hole in planar face: {e}") from None
        loops = kb_.face_loops(self.wrapped)
        try:
            return Face(_face_on_surface(self, Wire(WireNode(loops[0])),
                                         [Wire(WireNode(lp)) for lp in loops[1:]] + wires))
        except (ValueError, RuntimeError, kb_.BackendError):
            raise RuntimeError("Error adding interior hole in non-planar face with provided interior_wires") from None

    def _imprinted(self, data: list) -> list[Face]:
        """The face split along curves lying on it (the kernel's imprint), as faces"""
        body = kb_.face_sheet(self.wrapped)
        try:
            out = kg.imprint(body, 0, data)
        except KernelError as e:
            if e.kernel_code == "CurveDoesNotCut":
                return [self]  # the curves leave the face whole (the kernel's typed answer, not a refusal)
            raise kb_.refused("imprint", e) from None
        S = kb_.Sheet(out)
        faces = [Face(FaceNode(S, i)) for i in range(len(S._faces))]
        if self._reversed_flag():
            faces = [f._flipped() for f in faces]
        return faces

    def faces(self, select: Select = Select.ALL) -> ShapeList[Face]:
        return ShapeList([self]) if not self.is_empty else ShapeList()

    def face(self) -> Face:
        return self

    def _flipped(self) -> Face:
        """The face with its normal reversed"""
        if self._rec().kind == "plane":
            loops = kb_.face_loops(self.wrapped)
            n = Vector(kb_.surface_normal(self.wrapped))
            out = Face(kb_.make_face(loops[0], loops[1:], tuple(-n)))
            fr, rv = bf._attrs_of(self.wrapped)
            S = self._surf()
            bf.set_attrs(out.wrapped.body, (S.X, S.Y))
            return out
        sheet = kb_.face_sheet(self.wrapped)
        S2 = kb_.Sheet(kb_.NK().bake(sheet._shape))  # a copy: the flags are kept per body
        fr, rv = bf._attrs_of(self.wrapped)
        # (the axis a surface of revolution stands on stays with it)
        keep = fr if fr is not None and fr[0] == "A" else None
        bf.set_attrs(S2, keep, not rv, bf.extrusion_of(self.wrapped, recorded_only=True))
        return Face(FaceNode(S2, 0))

    # ---- constructors ----

    @classmethod
    def make_rect(cls, width: float, height: float, plane: Plane = Plane.XY) -> Face:
        return cls(_plane_face(plane, width, height))

    @classmethod
    def make_from_wires(cls, outer_wire: Wire, inner_wires: Iterable[Wire] | None = None) -> Face:
        return cls(outer_wire, inner_wires)

    @classmethod
    def extrude(cls, obj: Edge, direction: VectorLike) -> Face:
        """Extrude an Edge into a Face"""
        if not obj:
            raise ValueError("Can't extrude empty object")
        d = Vector(direction)
        # the kernel's walls face direction x tangent, as upstream's (OCCT's) prism face of an edge
        body = _kernel("extrude", kg.extrude_walls, _curve_data(obj), tuple(d.normalized()), d.length)
        node = _sheet_node(body)
        if isinstance(node, FaceNode):
            bf.note_extrusion(node.body, ("E", tuple(d.normalized())))
            if obj.geom_type == GeomType.LINE:
                # OCCT's prism of a line is a plane framed by the line's direction, normal direction x line
                x = obj.tangent_at(0).normalized()
                z = d.normalized().cross(x)
                if z.length > 1e-9:
                    bf.set_attrs(node.body, (tuple(x), tuple(z.normalized().cross(x))))
        return cls(node)

    @classmethod
    def revolve(cls, profile: Edge, angle: float, axis: Axis) -> Face:
        # the kernel turns positively only: a negative angle turns the other way about the reversed axis
        direction = Vector(axis.direction) if angle >= 0 else -Vector(axis.direction)
        body = _kernel("revolve", kg.revolve, _curve_data(profile), tuple(axis.position),
                       tuple(direction), math.radians(abs(angle)), False)
        node = _sheet_node(body)
        if isinstance(node, FaceNode):
            bf.note_extrusion(node.body, ("R", tuple(axis.position), tuple(axis.direction)))
        face = cls(node)
        if isinstance(node, FaceNode) and profile.geom_type == GeomType.LINE and face.geom_type in (
            GeomType.CYLINDER, GeomType.CONE
        ):
            # OCCT's surface of a line turned about an axis (GeomAdaptor_SurfaceOfRevolution) stands on the
            # axis turned to run along the line, at the height of the line's start, its frame left-handed so
            # u still turns the sweep's way: the kernel's frame keeps the sweep's axis, so the axis is
            # recorded ("A") for axis_of_rotation, the parameters left as they are
            start = Vector(profile @ 0)
            d = direction.normalized()
            z = d if (profile % 0).dot(d) >= 0 else -d
            o = Vector(axis.position) + d * (start - Vector(axis.position)).dot(d)
            bf.set_attrs(node.body, ("A", tuple(o), tuple(z)))
        # upstream's (OCCT's) surface of revolution faces (axis x radius) x profile tangent
        p = profile.position_at(0.5)
        rad = p - Vector(axis.position)
        want = Vector(axis.direction).cross(rad).cross(profile.tangent_at(0.5)) * (1 if angle >= 0 else -1)
        if isinstance(face, Face) and want.length > 1e-9 and face.normal_at(p).dot(want) < 0:
            face = face._flipped()
        return face

    @classmethod
    def sweep(cls, profile, path, transition=Transition.TRANSFORMED) -> Face:
        if len(profile.edges()) != 1 or len(path.edges()) != 1:
            raise ValueError("Use Shell.sweep for multi Edge objects")
        out = Shell.sweep(profile, path, transition)
        fs = out.faces()
        if len(fs) != 1:
            return cls(out.wrapped)
        face = fs[0]
        # upstream's (OCCT's) pipe face of an edge faces profile tangent x path tangent at the start
        p0 = profile.edges()[0].position_at(0.5)
        want = profile.edges()[0].tangent_at(0.5).cross(path.edges()[0].tangent_at(0))
        if want.length > 1e-9 and face.normal_at(p0).dot(want) < 0:
            face = face._flipped()
        return face

    @classmethod
    def make_surface_from_curves(cls, *args, **kwargs) -> Face:
        curve1, curve2 = None, None
        if args:
            if len(args) != 2 or type(args[0]) is not type(args[1]):
                raise TypeError("Both curves must be of the same type (both Edge or both Wire).")
            curve1, curve2 = args
        curve1 = kwargs.pop("edge1", curve1)
        curve2 = kwargs.pop("edge2", curve2)
        curve1 = kwargs.pop("wire1", curve1)
        curve2 = kwargs.pop("wire2", curve2)
        if kwargs:
            raise ValueError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")
        if not isinstance(curve1, (Edge, Wire)) or not isinstance(curve2, (Edge, Wire)):
            raise TypeError("Both curves must be of the same type (both Edge or both Wire).")
        if isinstance(curve1, Wire):
            e1, e2 = curve1.edges(), curve2.edges()
            if len(e1) != len(e2):
                raise ValueError("wires must have the same number of edges")
            faces = [cls.make_surface_from_curves(a, b) for a, b in zip(e1, e2)]
            if len(faces) == 1:
                return faces[0]
            return Shell(faces)
        body = _kernel("ruled surface", lambda: kg._keep(_native.ruled_between(
            kb_.NK(), _curve_data(curve1), _curve_data(curve2))))
        return cls(_sheet_node(body))

    @classmethod
    def make_bezier_surface(cls, points: list[list[VectorLike]], weights: list[list[float]] | None = None) -> Face:
        if len(points) < 2 or len(points[0]) < 2:
            raise ValueError("At least two control points must be provided (start, end)")
        if len(points) > 25 or len(points[0]) > 25:
            raise ValueError("The maximum number of control points is 25")
        if weights and (len(points) != len(weights) or len(points[0]) != len(weights[0])):
            raise ValueError("A weight must be provided for each control point")
        pts = [[tuple(Vector(p)) for p in row] for row in points]
        rows, cols = len(pts), len(pts[0])
        w = [[float(x) for x in row] for row in weights] if weights else [[1.0] * cols for _ in range(rows)]
        body = _kernel("bezier surface", lambda: kg._keep(_native.bezier_surface(
            kb_.NK(), [p for r in pts for p in r], [x for r in w for x in r], rows, cols)))
        return cls(_sheet_node(body))

    @classmethod
    def make_surface_from_array_of_points(cls, points: list[list[VectorLike]], tol: float = 1e-2,
                                          smoothing: tuple[float, float, float] | None = None,
                                          min_deg: int = 1, max_deg: int = 3) -> Face:
        """A spline surface through a grid of points (rows along v, columns along u)"""
        rows = len(points)
        cols = len(points[0]) if rows else 0
        if rows < 2 or cols < 2:
            raise ValueError("B-spline approximation failed")
        grid = [[tuple(Vector(p)) for p in row] for row in points]
        # rows along u, as upstream's surface has them
        try:
            res = _native.grid_through(kb_.NK(), [p for row in grid for p in row], rows, cols)
        except KernelError as e:
            raise ValueError(f"B-spline approximation failed: {e}") from None
        return cls(_sheet_node(kg._keep(res)))

    @classmethod
    def make_gordon_surface(cls, profiles: Iterable[VectorLike | Edge], guides: Iterable[VectorLike | Edge],
                            tolerance: float = 3e-4) -> Face:
        """A Gordon surface through a network of profile and guide curves (points allowed at the ends)"""
        def curve_of(x):
            if isinstance(x, (Vector, tuple, list)):
                return ("point", tuple(Vector(x)))
            if not x:
                raise ValueError("input Edge cannot be empty")
            return ("curve", kb_.curve(x.wrapped) if isinstance(x, Edge) else Wire(x.edges())._curve())

        ps = [curve_of(p) for p in profiles]
        gs = [curve_of(g) for g in guides]
        for lst in (ps, gs):
            for i, (k, _) in enumerate(lst):
                if k == "point" and 0 < i < len(lst) - 1:
                    raise ValueError("Only the first or last profile or guide may be a point")
        return cls(_sheet_node(_gordon(ps, gs, tolerance)))

    @staticmethod
    def _surface_exterior_edges(exterior) -> ShapeList[Edge]:
        ext = exterior if isinstance(exterior, Wire) else list(exterior) if isinstance(exterior, Iterable) else exterior
        if isinstance(ext, Wire):
            edges = ext.edges()
        elif isinstance(ext, Iterable) and all(isinstance(o, Edge) for o in ext):
            edges = ShapeList(ext)
        else:
            raise ValueError("exterior must be a Wire or list of Edges")
        if any(not e for e in edges):
            raise ValueError("exterior contains empty edges")
        return edges

    @classmethod
    def make_surface(cls, exterior, surface_points=None, interior_wires=None) -> Face:
        """A potentially non-planar face filling a boundary, through points, with holes"""
        edges = cls._surface_exterior_edges(exterior)
        pts = [tuple(Vector(p)) for p in surface_points] if surface_points else []
        face = _fill(edges, pts, "Error building non-planar face with provided exterior")
        if interior_wires:
            for w in interior_wires:
                if not w:
                    raise ValueError("interior_wires contain an empty wire")
            try:
                face = face.make_holes(list(interior_wires))
            except RuntimeError as e:
                raise RuntimeError("Error adding interior hole in non-planar face with provided "
                                   "interior_wires") from e
        if not face.is_valid:
            raise RuntimeError("non planar face is invalid")
        return face

    @classmethod
    def make_surface_patch(cls, edge_face_constraints=None, edge_constraints=None, point_constraints=None,
                           interior_edges=None) -> Face:
        """A non-planar patch bounded by edges, refined by points and interior edges.
        Tangency (C1 / C2) to support faces is not available on this backend: those edges bound the patch
        with positional (C0) continuity (a documented divergence)."""
        edges: list[Edge] = []
        if edge_face_constraints:
            for c in edge_face_constraints:
                edges.append(c[0])
        if edge_constraints:
            edges.extend(edge_constraints)
        pts: list[tuple] = []
        if point_constraints:
            pts.extend(tuple(Vector(p)) for p in point_constraints)
        if interior_edges:
            for e in interior_edges:
                pts.extend(tuple(e.position_at(t)) for t in (0.1, 0.3, 0.5, 0.7, 0.9))
        if not edges:
            raise RuntimeError("Error building non-planar face with provided constraints")
        face = _fill(edges, pts, "Error building non-planar face with provided constraints")
        if not face.is_valid or not face:
            raise RuntimeError("Non planar face is invalid")
        return face

    @classmethod
    def sew_faces(cls, faces: Iterable[Face]) -> list[ShapeList[Face]]:
        """Group contiguous faces"""
        fl = list(faces)
        if not fl:
            return []
        sewn = _sew_topods_faces([f.wrapped for f in fl])
        if sewn.kind not in ("face", "shell", "solid"):
            raise RuntimeError(f"SewedShape returned a {type(sewn).__name__} which was unexpected")
        if sewn.kind == "face":
            return [ShapeList([Face(sewn)])]
        S = sewn.body
        topo = S
        groups = _face_groups(topo)
        return [ShapeList(Face(FaceNode(S, i)) for i in g) for g in groups]

    @classmethod
    def _add_surface_holes(cls, surface_face: Face, interior_wires: Iterable[Wire]) -> Face:
        """Add interior wires as holes to a surface face"""
        wires = list(interior_wires)
        for w in wires:
            if not w:
                raise ValueError("interior_wires contain an empty wire")
        try:
            return surface_face.make_holes(wires)
        except RuntimeError as e:
            raise RuntimeError("Error adding interior hole in non-planar face with provided interior_wires") from e

    # ---- 2D features ----

    def fillet_2d(self, radius: float, vertices: Iterable[Vertex]) -> Face:
        verts = [v for v in vertices if not v.is_empty]
        if not verts:
            return self
        return self._corner_2d(verts, radius, chamfer=False)

    def chamfer_2d(self, distance: float, distance2: float | None, vertices: Iterable[Vertex],
                   edge: Edge | None = None) -> Face:
        verts = [v for v in vertices if not v.is_empty]
        if not verts:
            return self
        d2 = distance if distance2 is None else distance2
        if edge is not None:
            ends = [Vector(p) for p in (edge.position_at(0), edge.position_at(1))]
            for v in verts:
                if not any((Vector(v) - e).length < 1e-6 for e in ends):
                    raise ValueError("One or more vertices are not part of edge")
        return self._corner_2d(verts, (distance, d2, edge), chamfer=True)

    def _corner_2d(self, vertices, r, chamfer: bool) -> Face:
        node = self.wrapped
        corners = [tuple(Vector(v)) for v in vertices]
        if chamfer:
            d1, d2, ref = r
            ref_mid = None if ref is None else tuple(ref.position_at(0.5))
            args = (float(d1), float(d2), ref_mid)
        else:
            args = (float(r),)
        try:
            res = _native.corner_blend_2d(kb_.NK(), node.body._shape, int(node.index), corners, *args)
        except KernelError as e:
            if e.code == "InvalidInput" and ": " not in e.message:
                raise ValueError(e.message) from None
            raise ValueError(f"2D fillet / chamfer failed: {e}") from None
        out = Face(FaceNode(kb_.Sheet(res.shape), 0))
        self.copy_attributes_to(out, ["wrapped", "_NodeMixin__children"])
        return out

    # ---- projection / wrapping ----

    def project_to_shape(self, target_object: Shape, direction: VectorLike, hit=Hit.ALL) -> ShapeList:
        """Project the face onto a shape along a direction: the regions it casts on the target's faces"""
        from .silhouette import _project_profile_by_extrusion, visible_regions

        if isinstance(target_object, Vertex) or getattr(target_object, "_dim", None) == 0:
            raise TypeError("projection to a vertex is not supported")
        if hit == Hit.VISIBLE:
            return ShapeList(visible_regions(self, target_object, direction))
        regions = _project_profile_by_extrusion(self, target_object, direction)
        if callable(hit) and not isinstance(hit, Hit):
            faces = ShapeList(f for r in regions for f in r.faces())
            return ShapeList(hit(faces.sort_by(Axis(self.center(), direction))))
        if hit == Hit.NEAREST:
            regions = regions[:1]
        elif hit == Hit.FARTHEST:
            regions = regions[-1:]
        out: ShapeList = ShapeList()
        for r in regions:
            fs = r.faces()
            out.append(fs[0] if len(fs) == 1 else r)
        return out

    def silhouette_edges(self, direction: VectorLike | None = None, *, eye: VectorLike | None = None):
        from .silhouette import Viewer, silhouette_edges

        if direction is not None and eye is None:
            viewer = Viewer.along(direction)
        elif eye is not None and direction is None:
            viewer = Viewer.at(eye)
        else:
            raise ValueError("one of direction or eye must be given")
        return silhouette_edges(self, viewer)

    def uv_frame(self, location: Location, tolerance: float = 1e-4):
        from .uv_write import UVFrame

        return UVFrame.at(self, location, tolerance)

    def offset_2d(self, amount: float, kind: Kind = Kind.ARC, tolerance: float = 1e-4) -> ShapeList[Face]:
        if self.is_empty:
            raise ValueError("Can't offset an empty face")
        from .uv_offset import offset_face_2d

        return offset_face_2d(self, amount, kind, tolerance)

    def wrap(self, planar_shape, surface_loc: Location, tolerance: float = 1e-4):
        if self.is_empty:
            raise ValueError("Can't wrap around an empty face")
        frame = self.uv_frame(surface_loc, tolerance)
        if isinstance(planar_shape, Edge):
            return frame.write_edge(planar_shape)
        if isinstance(planar_shape, Wire):
            return frame.write_wire(planar_shape)
        if isinstance(planar_shape, Face):
            pieces = frame.write_face(planar_shape)
            return pieces[0] if len(pieces) == 1 else Shell(pieces)
        raise TypeError(f"planar_shape must be of type Edge, Wire, Face not {type(planar_shape)}")

    def wrap_faces(self, faces: Iterable[Face], path, start: float = 0.0, tolerance: float = 1e-4):
        face_list = list(faces)
        if not face_list:
            return ShapeList()
        path_length = path.length
        leftmost = min(f.bounding_box().min.X for f in face_list)
        out: ShapeList = ShapeList()
        for f in face_list:
            bb = f.bounding_box()
            cx = (bb.min.X + bb.max.X) / 2
            along = start + (cx - leftmost) / path_length
            if path.is_closed:
                along %= 1.0
            pp = path.position_at(along)
            loc = Location(Plane(pp, x_dir=path.tangent_at(along), z_dir=self.normal_at(pp)))
            frame = self.uv_frame(loc, tolerance)
            out.extend(frame.write_face(f.moved(Location((-cx, 0, 0)))))
        return out

    @property
    def uv_face_with_map(self):
        """The face's boundary in its (u, v) parameter space as a planar face on Plane.XY, and the map from
        each source edge (by hash of its node) to (source edge, uv edge)"""
        self._needs_geometry("surface")
        return _uv_face_with_map(self)

    @property
    def uv_face(self) -> Face:
        self._needs_geometry("surface")
        return self.uv_face_with_map[0]

    def geom_adaptor(self):
        self._needs_geometry("surface")
        raise kb_.unsupported("Face.geom_adaptor (an OCCT Geom_Surface)",
                              "use position_at / derivative_at / param_at_point")

    # sheet-metal helpers
    def fold_lines(self) -> ShapeList[Edge]:
        sheet = self._sheet_selected_from()
        return ShapeList(e for e in self.edges() if _fold_partner_of(e, self, sheet))

    def rims(self) -> ShapeList[Edge]:
        from .one_d import topo_explore_connected_faces

        sheet = self._sheet_selected_from()
        return ShapeList(e for e in self.edges() if len(topo_explore_connected_faces(e, sheet)) == 1)

    def _sheet_selected_from(self) -> Shape:
        parent = self.topo_parent
        if parent is None or parent.is_empty or (len(parent.faces()) < 2 and not isinstance(parent, Shell)):
            raise ValueError("this face was not selected from a sheet, so its neighbours are unknown - take it "
                             "from the sheet, as in sheet.flats()[0]")
        return parent

    @classmethod
    def _on_surface_of(cls, surface: Face, outer: list[EdgeNode], inners: list[list[EdgeNode]]) -> Face:
        return cls(_face_on_surface(surface, Wire(WireNode(outer)), [Wire(WireNode(lp)) for lp in inners]))


def _plane_face(plane: Plane, width: float, height: float) -> FaceNode:
    w = Wire.make_rect(width, height, plane)
    node = kb_.make_face(w._edge_nodes(), [], tuple(plane.z_dir))
    bf.set_attrs(node.body, (tuple(plane.x_dir), tuple(plane.y_dir)))
    return node


def _check_holes_inside(node: FaceNode, inners: list[Wire]) -> None:
    if not inners:
        return
    loops = kb_.face_loops(node)
    if len(loops) != 1 + len(inners):
        raise ValueError("the inner wires are not inside the outer wire")


def _face_on_surface(surface: Face, outer: Wire, inners: list[Wire]) -> FaceNode:
    """A face bounded by wires lying on another face's surface (the kernel's face_on_surface)"""
    loops = [[[(k, list(v)) for k, v in e.wrapped.pieces] for e in w.edges()] for w in [outer] + inners]
    node = surface.wrapped
    if surface._rec().kind == "plane":
        try:
            return kb_.make_face(outer._edge_nodes(), [w._edge_nodes() for w in inners],
                                 tuple(surface.normal_at()))
        except kb_.BackendError as e:
            raise ValueError(f"Unable to build a face from the wires: {e}") from None
    try:
        res, reversed_ = _native.face_on_surface(kb_.NK(), node.body._shape, int(node.index), loops)
    except KernelError as e:
        if e.code == "InvalidInput" and ": " not in e.message:
            raise RuntimeError(e.message) from None
        raise kb_.refused("face on surface", e) from None
    face = Face(FaceNode(kb_.Sheet(res.shape), 0))
    if reversed_ != surface._reversed_flag():
        face = face._flipped()
    return face.wrapped


def _gordon(ps, gs, tol):
    """A Gordon surface: the kernel's gordon_surface; point profiles / guides become tiny curves"""
    def data(item):
        k, v = item
        if k == "curve":
            return [(pk, list(pv)) for pk, pv in v.data()]
        # a point: a degenerate (zero-length) linear curve
        return [("nurbs", [1.0, 2.0, *v, 1.0, *v, 1.0, 0.0, 0.0, 1.0, 1.0])]

    try:
        return kg._keep(_native.gordon_surface(kb_.NK(), [data(p) for p in ps], [data(g) for g in gs]))
    except KernelError as e:
        raise ValueError(f"Unable to build a Gordon surface: {e}") from None


def _fill(edges: list[Edge], pts: list, message: str) -> Face:
    """A smooth surface filling closed boundary edges (through interior points): the kernel's fill"""
    curves = [list(kb_.curve(e.wrapped).data()) for e in edges]
    try:
        if pts:
            body = kg._keep(_native.fill_through(kb_.NK(), curves, [tuple(p) for p in pts]))
        else:
            body = kg._keep(_native.fill_boundary(kb_.NK(), curves))
    except KernelError as e:
        raise RuntimeError(message) from e
    return Face(_sheet_node(body))


def _face_groups(topo) -> list[list[int]]:
    # topo: a body with face / edge records (topology/_kbody.py)
    """Faces of a sewn body grouped by connection through shared edges"""
    nf = len(topo._faces)
    parent = list(range(nf))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for e in topo._edges:
        fs = list(e.faces)
        for a in fs[1:]:
            ra, rb = find(fs[0]), find(a)
            if ra != rb:
                parent[ra] = rb
    groups: dict[int, list[int]] = {}
    for i in range(nf):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _uv_face_with_map(face: Face):
    """Each boundary edge mapped into (u, v) by the kernel (face_uv_boundary): a line where it is straight
    there, else a spline"""
    node = face.wrapped
    try:
        pieces, counts = _native.face_uv_boundary(kb_.NK(), node.body._shape, int(node.index),
                                                  face._surf().definition)
    except KernelError as e:
        raise kb_.refused("uv face", e) from None
    edge_map: dict[int, tuple[Edge, Edge]] = {}
    wires_uv: list[Wire] = []
    k = 0
    for w, n in zip([face.outer_wire()] + list(face.inner_wires()), counts):
        uv_edges: list[Edge] = []
        for e, pcs in zip(w.edges(), pieces[k:k + n]):
            ue = Edge(EdgeNode([(pk, list(v)) for pk, v in pcs]))
            uv_edges.append(ue)
            edge_map[hash(e.wrapped)] = (e, ue)
        k += n
        wires_uv.append(Wire(uv_edges))
    uvf = Face(wires_uv[0], wires_uv[1:])
    return uvf, edge_map


def _coplanar_pair(edge: Edge, sheet: Shape):
    from .one_d import topo_explore_connected_faces

    beside = [Face(r) if not isinstance(r, Face) else r for r in topo_explore_connected_faces(edge, sheet)]
    if len(beside) != 2 or any(f.geom_type != GeomType.PLANE for f in beside):
        return None
    normals = [f.normal_at(f.center()) for f in beside]
    if normals[0].cross(normals[1]).length > TOLERANCE:
        return None
    return beside[0], beside[1]


def _fold_partner_of(edge: Edge, face: Face, sheet: Shape):
    if edge.geom_type != GeomType.LINE:
        return None
    pair = _coplanar_pair(edge, sheet)
    if pair is None:
        return None
    return next((o for o in pair if not o.is_same(face)), None)



class Shell(Mixin2D):
    """A connected set of faces"""

    order = 2.5
    build123d_type = "Shell"

    def __init__(self, obj: Any = None, label: str = "", color: Color | None = None, parent=None,
                 tolerance: float = TOLERANCE):
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        if isinstance(obj, Iterable) and not isinstance(obj, (Node, Shape)):
            lst = list(obj)
            obj = lst[0] if len(lst) == 1 else (lst if lst else None)
        if isinstance(obj, Face):
            if not obj:
                raise ValueError("Can't create a Shell from empty Face")
            obj = ShellNode(kb_.face_sheet(obj.wrapped)) if not obj._reversed_flag() else \
                CompoundNode([obj.wrapped])
        elif isinstance(obj, list):
            obj = Shell._sewn_node(obj, tolerance, require_one=True)
        elif isinstance(obj, Shape):
            obj = obj.wrapped
        super().__init__(obj, label, color, parent)

    @staticmethod
    def _sewn_node(faces: list, tol: float, require_one: bool) -> Node:
        # a Sketch or Shell among the faces gives its faces (OCCT sews any shape's faces)
        faces = [x for f in faces if not f.is_empty for x in ([f] if f.wrapped.kind == "face" else f.faces())]
        if not faces:
            return None
        # each face the way round it is held (a face reversed by a flag turned over): the kernel orients
        # what it sews by its faces
        bodies = [kb_.oriented_sheet(f.wrapped)._shape for f in faces]
        body, closed = _sew_bodies(bodies, tol)
        if 0 < tol < kb_.NK().resolution:
            gap = kb_.NK_native().sew_gap(kb_.NK(), bodies)
            if gap > tol:
                raise ValueError(f"faces are {gap:.3g} apart, more than tolerance={tol:g}")
        P = kb_.Part(body) if closed else kb_.Sheet(body)
        # the faces and edges the sew leaves as they were are the inputs' own (topology/_topods.py kept_map)
        P._cache["b3d_place_operands"] = [f.wrapped for f in faces]
        P._cache["b3d_place_faces"] = True
        if require_one:
            try:
                topo_faces, topo_edges = P._faces, P._edges
            except KernelError as e:
                raise kb_.refused("sew", e) from None
            if len(_face_groups(P)) != 1:
                raise ValueError("the faces do not sew into one connected shell")
            if any(len(e.faces) > 2 for e in topo_edges):
                raise ValueError("the faces sew into non-manifold topology")
            if len(topo_faces) != len(faces):
                raise ValueError("sewing changed the faces")
        return ShellNode(P)

    @classmethod
    def _sewn(cls, faces: list, tol: float = TOLERANCE, require_one: bool = True) -> Shell:
        out = cls(Shell._sewn_node(faces, tol, require_one))
        if SkipClean.clean:
            out = out.clean()
        return out

    @property
    def is_manifold(self) -> bool:
        w = self.wrapped
        if not isinstance(w, ShellNode):
            return False
        P = w.body
        try:
            edges = P._edges
        except KernelError:
            return False
        # every edge between two faces (a seam: one face on both sides)
        return all(len(e.faces) == 2 or (e.seam and len(e.faces) == 1) for e in edges) \
            and len(_face_groups(P)) == 1

    @property
    def volume(self) -> float:
        """The enclosed volume of a closed (manifold) shell, else 0"""
        if self.is_empty or not self.is_manifold:
            return 0.0
        try:
            return abs(self.wrapped.body._shape.volume)
        except KernelError as e:
            raise kb_.refused("volume", e) from None

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        return self.compute_mass(mass_unit, length_unit)

    def center(self) -> Vector:
        """Center of mass of the shell, as upstream takes it: the linear properties of its edges, each edge
        once for every face it bounds (BRepGProp.LinearProperties_s)"""
        self._needs_geometry("center")
        tot, acc = 0.0, Vector()
        for f in self.faces():
            # every use of an edge in the face's loops (a seam twice), as OCCT's explorer meets them
            for e in (Edge(n) for lp in kb_.face_loops(f.wrapped) for n in lp):
                length = e.length
                tot += length
                acc += e.center(CenterOf.MASS) * length
        return acc / tot if tot else Vector()

    def location_at(self, surface_point: VectorLike, *, x_dir: VectorLike | None = None) -> Location:
        face = self.faces().sort_by(lambda f: f.distance_to(surface_point))[0]
        return face.location_at(surface_point, x_dir=x_dir)

    def bends(self) -> ShapeList[Face]:
        return self.faces().filter_by(GeomType.CYLINDER)

    def flats(self) -> ShapeList[Face]:
        return self.faces().filter_by(GeomType.PLANE)

    def fold_lines(self) -> ShapeList[Edge]:
        return ShapeList(e for e in self.edges() if e.geom_type == GeomType.LINE
                         and _coplanar_pair(e, self) is not None)

    def rims(self) -> ShapeList[Edge]:
        from .one_d import topo_explore_connected_faces

        out = ShapeList()
        for e in self.edges():
            beside = topo_explore_connected_faces(e, self)
            if len(beside) == 1 and Face(beside[0]).geom_type == GeomType.PLANE:
                out.append(e)
        return out

    def clean(self) -> Shell:
        """Merge touching coplanar faces into one (upstream's UnifySameDomain on planar faces)"""
        faces = list(self.faces())
        if not faces:
            return self
        try:
            S = kb_.Sheet(_native.unify_same_domain(kb_.NK(), [kb_.face_sheet(f.wrapped)._shape for f in faces]).shape)
        except KernelError as e:
            raise kb_.refused("clean", e) from None
        if len(S._faces) == len(faces):
            return self
        out = Shell(ShellNode(S))
        self.copy_attributes_to(out, ["wrapped", "_NodeMixin__children"])
        out._history = self._history
        return out

    def _bool(self, op: str, others):
        if op == "cut":
            mine = list(self.faces())
            rest = []
            for o in others:
                for f in o.faces():
                    hit = [m for m in mine if _same_face(m, f)]
                    if hit:
                        mine = [m for m in mine if not any(m is h for h in hit)]
                    else:
                        rest.append(f)
            if not rest and len(mine) < len(self.faces()):
                if not mine:
                    return Shell()
                return Shell(Shell._sewn_node(mine, TOLERANCE, False))
        return super()._bool(op, others)

    @classmethod
    def extrude(cls, obj: Wire, direction: VectorLike) -> Shell:
        d = Vector(direction)
        # each wall facing direction x its edge's tangent (OCCT's prism faces), however the wire winds
        body = _kernel("extrude", kg.extrude_walls, _curve_data(obj), tuple(d.normalized()), d.length)
        return cls(ShellNode(kb_.Sheet(body)))

    @classmethod
    def loft(cls, objs: Iterable[Vertex | Wire], ruled: bool = False) -> Shell:
        sections = []
        for o in objs:
            if isinstance(o, Vertex):
                raise kb_.unsupported("a loft to a point")
            sections.append([(k, list(v)) for k, v in o._curve().data()])
        if len(sections) < 2:
            raise ValueError("More than one wire is required")
        body = _kernel("loft", lambda: kg._keep(_native.loft_sections(kb_.NK(), sections, bool(ruled), False)))
        return cls(ShellNode(kb_.Sheet(body)))

    @classmethod
    def make_loft(cls, objs: Iterable[Vertex | Wire], ruled: bool = False) -> Shell:
        warnings.warn("Shell.make_loft is deprecated; use Shell.loft instead.", DeprecationWarning, stacklevel=2)
        return cls.loft(objs, ruled)

    @classmethod
    def revolve(cls, profile, angle: float, axis: Axis) -> Shell:
        body = _kernel("revolve", kg.revolve, _curve_data(Wire(profile.edges())), tuple(axis.position),
                       tuple(axis.direction), math.radians(angle), False)
        return cls(ShellNode(kb_.Sheet(body)))

    @classmethod
    def sweep(cls, profile, path, transition=Transition.TRANSFORMED) -> Shell:
        pw = Wire(path.edges())
        pwire = Wire(profile.edges())
        place = _sweep_placement([pwire], pw)
        prof = _curve_data(pwire if place is None else place * pwire)
        path_data = list(pw._curve().data())
        body = _kernel("sweep", kg.sweep, prof, path_data, "fixed", None, False, transition.name.lower())
        out = cls(ShellNode(kb_.Sheet(body)))
        if SkipClean.clean:
            out = out.clean()
        pe = profile.edges()
        if len(pe) == 1 and len(pw.edges()) > 1 and out.faces():  # (Face.sweep orients one edge on one)
            # upstream's (OCCT's) pipe faces of an edge face profile tangent x path tangent at the start
            p0 = pe[0].position_at(0.5)
            want = pe[0].tangent_at(0.5).cross(pw.tangent_at(0))
            first = min(out.faces(), key=lambda f: (f.center() - p0).length)
            if want.length > 1e-9 and first.normal_at(p0).dot(want) < 0:
                out = -out
        return out


def _sweep_placement(profile_wires: list, path: Wire) -> Location | None:
    """Where a sweep's profile sits on its path, as OCCT's BRepFill_SectionPlacement finds it: the path
    crosses the plane of a planar profile there (the crossing nearest the profile), else the path point
    nearest the profile; a profile whose plane holds the path sits at its start. The kernel sweeps a profile
    from the path start, so the profile is carried back there from that point (the path's corrected frame
    there to the one at the start); None when it is at the start already."""
    from build123d.build_enums import FrameMethod  # pylint: disable=import-outside-toplevel

    profile = profile_wires[0]  # the outer wire: the holes lie in its plane
    edges = profile.edges()
    plane = profile.common_plane()
    single_line = len(edges) == 1 and edges[0].geom_type == GeomType.LINE
    point = None
    if plane is not None and not single_line:
        if all(abs(plane.to_local_coords(path @ (i / 8)).Z) <= TOLERANCE for i in range(9)):
            return None  # the path lies in the profile's plane
        crossings = [Vector(v) for v in path.intersect(plane) if isinstance(v, Vertex)]
        if crossings:
            point = min(crossings, key=lambda p: profile.distance_to(p))
    if point is None:
        _, _, point = profile.distance_to_with_closest_points(path)
    u = path.param_at_point(point)
    if u <= 1e-9:
        return None
    start = path.location_at(0, frame_method=FrameMethod.CORRECTED)
    there = path.location_at(u, frame_method=FrameMethod.CORRECTED)
    return start * there.inverse()

def _same_face(a: Face, b: Face) -> bool:
    if a.is_same(b):
        return True
    aa, ca = kb_.face_props(a.wrapped)
    ab, cb = kb_.face_props(b.wrapped)
    return abs(aa - ab) < 1e-7 * max(1.0, aa) and (Vector(ca) - Vector(cb)).length < 1e-7 * max(1.0, math.sqrt(aa)) and \
        a._rec().kind == b._rec().kind


def sort_wires_by_build_order(wire_list: list[Wire]) -> list[list[Wire]]:
    """Group wires into [outer, inner...] lists by containment of planar areas"""
    wires = list(wire_list)
    if len(wires) < 2:
        return [wires]
    faces = []
    for w in wires:
        try:
            faces.append(Face(w))
        except kb_.CLEAN_ERRORS + (ValueError,):
            faces.append(None)
    order = sorted(range(len(wires)), key=lambda i: -(faces[i].area if faces[i] is not None else 0))
    groups: list[list[Wire]] = []
    owners: list[int] = []
    for i in order:
        placed = False
        for g, o in zip(groups, owners):
            if faces[o] is not None and faces[o].is_inside(wires[i].position_at(0)) and len(g) >= 1:
                g.append(wires[i])
                placed = True
                break
        if not placed:
            groups.append([wires[i]])
            owners.append(i)
    return groups


# Shell(faces) sews here, honouring tolerance= (marks the constructor so the sheet-metal fill-in that sews
# for backends without it steps aside)
Shell.__init__._sheet_fallback = True  # type: ignore[attr-defined]

_CLS["Face"] = Face
_CLS["Shell"] = Shell


def __getattr__(name: str):
    """Upstream helpers the faber backend has not ported: importable, refused when used"""
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _bridge

    return _bridge.missing(f"{__name__}.{name}")

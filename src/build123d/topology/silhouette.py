"""
build123d topology

name: silhouette.py
by:   Gumyr (upstream); faber backend rewrite of the kernel-facing parts

desc:
    The silhouette of a shape as seen along a direction or from an eye point,
    and what follows from it: the faces split along their contours, the
    fragments that face the viewer, and the shadows faces and curves cast on
    a plane. Internal; the projection operations build on these.

    The contour of a face is where its normal is perpendicular to the line of
    sight. On a cylinder or a cone it is the surface's own lines, on a sphere
    its circle; on any other surface (a torus, a B-spline patch) it is traced
    in the face's parameter space, each point solved onto the contour and
    evaluated on the surface, and interpolated in 3D through those points. The
    contours, the test of a normal turning through the view, the shadows and
    the imprints are the active kernel's (ICadKernel contour_curves,
    face_turns_through, curve_shadows, split_face, extrude_face, sew_regions);
    this module only puts them together.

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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from mechfaber_cad_kernel import _native

from build123d._knodes import CompoundNode, FaceNode, ShellNode, SolidNode
from build123d.build_enums import GeomType
from build123d.geometry import TOLERANCE, Axis, BoundBox, Location, Plane, Vector, VectorLike

from . import _bridge as kb_
from .one_d import Edge, Wire
from .shape_core import Shape, ShapeList, _leaves
from .utils import find_max_dimension
from .zero_d import Vertex

# the widest shadow a fragment edge-on to the direction may cast and still cast none: the kernel's
# resolution (2e-5)
_SLIVER = 2e-5

if TYPE_CHECKING:  # pragma: no cover
    from .two_d import Face, Shell


def _face_cls():
    from .two_d import Face

    return Face


@dataclass(frozen=True)
class Viewer:
    """Where a shape is seen from: along a direction (parallel) or from an
    eye point (perspective)."""

    direction: Vector | None = None
    eye: Vector | None = None

    @classmethod
    def along(cls, direction: VectorLike) -> Viewer:
        return cls(direction=Vector(direction).normalized())

    @classmethod
    def at(cls, eye: VectorLike) -> Viewer:
        return cls(eye=Vector(eye))

    def __post_init__(self):
        if (self.direction is None) == (self.eye is None):
            raise ValueError("one of direction or eye must be given")

    def direction_at(self, point: VectorLike) -> Vector:
        if self.direction is not None:
            return self.direction
        assert self.eye is not None
        return (Vector(point) - self.eye).normalized()


# ----------------------------------------------------------------------------- contours


def _nk():
    return kb_.NK()


def _view(viewer: Viewer) -> dict:
    if viewer.direction is not None:
        return {"direction": tuple(viewer.direction)}
    return {"eye": tuple(viewer.eye)}


def _face_at(face) -> tuple[Any, int]:
    node = face.wrapped
    return node.body._shape, node.index


def _pieces(edge) -> list:
    return [(k, [float(x) for x in v]) for k, v in edge.wrapped.pieces]


def contour_edges(face: Face, viewer: Viewer) -> ShapeList[Edge]:
    """The contour of ``face`` for the view, as edges on its surface, trimmed to the face (pieces running
    along its boundary left out)"""
    if face.is_empty or face.is_planar is not None:
        return ShapeList()
    from build123d._knodes import EdgeNode

    shape, index = _face_at(face)
    curves = _native.contour_curves(_nk(), shape, index, **_view(viewer))
    return ShapeList(Edge(EdgeNode([(k, list(v)) for k, v in pieces])) for pieces in curves if pieces)


def silhouette_edges(face: Face, viewer: Viewer) -> ShapeList[Edge]:
    """The silhouette of ``face`` for the view: its contour edges, less any running along its boundary.

    Raises:
        RuntimeError: a face that should carry a contour has none
    """
    edges = contour_edges(face, viewer)
    if not edges and face.is_planar is None and _normal_turns_through(face, viewer):
        raise RuntimeError(
            f"a {face.geom_type.name} face turns through the viewing direction "
            "but the kernel found no contour on it"
        )
    return edges


_GRAZING = 1e-3


def _normal_turns_through(face: Face, viewer: Viewer) -> bool:
    """Does the face's normal change sign against the viewing direction over the face?"""
    shape, index = _face_at(face)
    return _native.face_turns_through(_nk(), shape, index, **_view(viewer))


# ----------------------------------------------------------------------------- splitting


class _SplitHistory:
    """What became of each face of a shape split along its silhouette"""

    def __init__(self, fragments: dict | None = None, untouched: list | None = None):
        self._fragments = fragments or {}       # key of an original face -> nodes of its fragments
        self._untouched = untouched or []

    def modified(self, node) -> list:
        return list(self._fragments.get(_fkey(node), []))

    def trace(self, _nodes=None) -> "_SplitHistory":
        return self

    def is_untouched(self, node) -> bool:
        k = _fkey(node)
        return any(_fkey(u) == k for u in self._untouched)

    def is_modified(self, node) -> bool:
        k = _fkey(node)
        return any(_fkey(f) == k for fs in self._fragments.values() for f in fs)


def _fkey(node) -> tuple:
    if node.kind != "face":
        return (id(node),)
    a, c = kb_.face_props(node)
    return (round(a, 6), tuple(round(x, 5) for x in c))


def _imprinted(shape, faces: list, viewer: Viewer, untouched: list) -> tuple[Any, dict]:
    """(native shape with each face split along its silhouette, {face index: [result face indices]} of the
    faces split): the kernel's split_face one face at a time, the indices followed by its lineage"""
    where = {i: [i] for i in range(len(faces))}
    split: list[int] = []
    for i, f in enumerate(faces):
        edges = silhouette_edges(f, viewer)
        if not edges:
            untouched.append(f.wrapped)
            continue
        pieces = [pc for e in edges for pc in _pieces(e)]
        for j in where[i]:
            res = _native.split_face(_nk(), shape, j, pieces)
            moved = {old: new for (_op, kind, old), new in res.lineage["modified"] if kind == "face"}
            where = {k: [n for o in v for n in moved.get(o, [])] for k, v in where.items()}
            shape = res.shape
        split.append(i)
    return shape, {i: where[i] for i in split}


def split_by_silhouette(shape: Shape, viewer: Viewer):
    """``shape`` with each face split along its contour, and the record of which face became which
    fragments. A face with no contour is left as it is."""
    Face = _face_cls()
    fragments: dict = {}
    untouched: list = []
    out_nodes = []
    for leaf in _leaves(shape.wrapped):
        if leaf.kind in ("solid", "shell"):
            P = leaf.body
            faces = [Face(FaceNode(P, i)) for i in range(len(P._faces))]
            body, made = _imprinted(P._shape, faces, viewer, untouched)
            newP = type(P)(body) if made else P
            for i, idx in made.items():
                fragments[_fkey(faces[i].wrapped)] = [FaceNode(newP, j) for j in idx]
            out_nodes.append(SolidNode(newP) if leaf.kind == "solid" else ShellNode(newP))
        elif leaf.kind == "face":
            f = Face(leaf)
            sheet = kb_.face_sheet(leaf)
            body, made = _imprinted(sheet._shape, [f], viewer, untouched)
            if not made:
                out_nodes.append(leaf)
                continue
            S = kb_.Sheet(body)
            parts = [FaceNode(S, j) for j in made[0]]
            fragments[_fkey(leaf)] = parts
            out_nodes.extend(parts)
        else:
            out_nodes.append(leaf)
    history = _SplitHistory(fragments, untouched)
    if len(out_nodes) == 1 and not isinstance(out_nodes[0], FaceNode):
        result = Shape.cast(out_nodes[0])
    elif len(out_nodes) == 1 and len(_leaves(shape.wrapped)) == 1 and shape.wrapped.kind == "face":
        result = Face(out_nodes[0])
    else:
        from .composite import Compound

        result = Compound(CompoundNode(out_nodes))
    return result, history


def front_facing(faces: ShapeList[Face], viewer: Viewer) -> ShapeList[Face]:
    """The faces that look toward the viewer (judged where the normal lies most nearly along the view)"""
    kept: ShapeList[Face] = ShapeList()
    for face in faces:
        point = face.interior_point()
        most = face.normal_at(point).dot(viewer.direction_at(point))
        if face.is_planar is None:
            for u, v in ((u, v) for u in (0.2, 0.5, 0.8) for v in (0.2, 0.5, 0.8)):
                if face.is_inside(u, v):
                    along = face.normal_at(u, v).dot(viewer.direction_at(face.position_at(u, v)))
                    most = max(most, along, key=abs)
        if most < -_GRAZING:
            kept.append(face)
    return kept


def visible_faces(shape: Shape, viewer: Viewer) -> ShapeList[Face]:
    split, _ = split_by_silhouette(shape, viewer)
    return front_facing(split.faces(), viewer)


def _edge_on(face: Face, direction: VectorLike) -> bool:
    if face.is_empty:
        return False
    direction = Vector(direction).normalized()
    plane = face.is_planar
    if plane is not None:
        return abs(plane.z_dir.dot(direction)) < TOLERANCE
    if face.geom_type == GeomType.CYLINDER:
        axis = face.axis_of_rotation
        if axis is None:
            return False
        along = axis.direction
    else:
        swept = face.extrusion_direction
        if swept is None:
            return False
        along = swept
    return along.cross(direction).length < TOLERANCE


def _project_profile_by_extrusion(profile: Face, target: Shape, direction: VectorLike,
                                  keep_edge_on: bool = False) -> ShapeList:
    """The regions of a target's surface that a profile covers when swept along a direction, nearest first:
    each target face intersected with the profile's column (a kernel boolean of the face's sheet with the
    prism), the pieces sewn into connected regions"""
    if isinstance(target, Vertex):
        raise TypeError("projection to a vertex is not supported")
    Face = _face_cls()
    direction = Vector(direction)
    reach = find_max_dimension([profile, target]) * 2 + 1.0
    if profile.is_planar is None and target.faces() and all(f.is_planar is not None for f in target.faces()):
        return _shadow_outline_projection(profile, target, direction, keep_edge_on)
    col = _column(profile, direction.normalized(), reach)
    column = BoundBox(Shape.cast(SolidNode(col)), optimal=False)
    pieces = []
    for tf in target.faces():
        if not keep_edge_on and _edge_on(tf, direction):
            continue
        fb = tf.bounding_box(optimal=False)
        if not column.intersects(fb, TOLERANCE):
            continue
        sheet = kb_.face_sheet(tf.wrapped)._shape
        try:
            res = _nk().boolean("common", sheet, [col._shape])
        except kb_.KernelError as e:
            if e.code == "Empty":
                continue
            raise kb_.refused("projection", e) from None
        # the pieces of the target face (the lineage of operand 0), not the column's walls inside it
        on_face = sorted({i for (op, kind, _), new in res.lineage["modified"] if op == 0 and kind == "face"
                          for i in new})
        S = kb_.Sheet(res.shape)
        for i in on_face:
            f = Face(FaceNode(S, i))
            if tf._reversed_flag():
                f = f._flipped()
            if f.area > TOLERANCE and column.covers(f.bounding_box(optimal=False), 1e-6):
                pieces.append(f)
    if not pieces:
        return ShapeList()
    regions: ShapeList = ShapeList()
    sheets = [kb_.face_sheet(f.wrapped)._shape for f in pieces]
    try:
        sewn = _native.sew_regions(_nk(), sheets, TOLERANCE)
    except kb_.KernelError as e:
        raise kb_.refused("projection", e) from None
    from .two_d import Shell

    for res, members in sewn:
        if len(members) == 1:
            regions.append(pieces[members[0]])
            continue
        S = kb_.Sheet(res.shape)
        if len(S._faces) == 1:
            regions.append(Face(FaceNode(S, 0)))
        else:
            regions.append(Shell(ShellNode(S)))
    return regions.sort_by(Axis(profile.center(), direction))


def _shadow_outline_projection(profile: Face, target: Shape, direction: Vector, keep_edge_on: bool) -> ShapeList:
    """A curved profile cast onto planar target faces: its boundary projected onto each face's plane along the
    direction (exact affine images), the face it bounds there intersected with the target face. Right for a
    profile that does not fold back along the direction, as a fragment split along its silhouette does not"""
    Face = _face_cls()
    d = direction.normalized()
    out: ShapeList = ShapeList()
    c = profile.center()
    for tf in target.faces():
        if not keep_edge_on and _edge_on(tf, d):
            continue
        n = tf.normal_at()
        plane = Plane(origin=tf.center(), z_dir=n)
        # each wire's shadows chained into the loops they make: a slit dropped (a seam's two
        # halves cast on one segment) parts a wire into two loops, as a torus' outer wire, its
        # rims joined by the seam, casts the ring's outer rim and its hole; the outer loop is the
        # one whose box holds the others'
        loops = []
        for w in [profile.outer_wire()] + list(profile.inner_wires()):
            es = _shadows_of(w.edges(), plane, d, drop_slits=True)
            if es:
                loops.extend(Wire.combine(es, 1e-6))
        if not loops:
            continue
        loops.sort(key=lambda lp: -lp.bounding_box(optimal=False).diagonal)
        shadow = Face(kb_.make_face(loops[0]._edge_nodes(), [lp._edge_nodes() for lp in loops[1:]], tuple(n)))
        # only surfaces ahead of the profile
        if (tf.center() - c).dot(d) < 0 and (shadow.center() - c).dot(d) < 0:
            continue
        # a fragment nearly edge-on to the direction (a free-form wall swept along it, skinned
        # through its sections) casts a sliver no wider than the kernel's resolution (2e-5): no
        # shadow. Its width is twice its area over its perimeter.
        if 2 * shadow.area <= _SLIVER * shadow.outer_wire().length:
            continue
        got = kb_.faces_boolean("intersect", [shadow.wrapped], [tf.wrapped])
        for node in got:
            f = Face(node)
            if f.area > TOLERANCE:
                if f.normal_at().dot(n) < 0:
                    f = f._flipped()
                out.append(f)
    return out.sort_by(Axis(c, d))


def _column(face: Face, direction: Vector, reach: float):
    """The solid a face sweeps along a direction (a faber Part): ICadKernel extrude_face (a planar face's prism,
    a curved face swept with ruled walls)"""
    shape, index = _face_at(face)
    try:
        res = _native.extrude_face(_nk(), shape, index, tuple(direction), float(reach))
    except kb_.KernelError as e:
        raise kb_.refused("projection column", e) from None
    return kb_.Part(res.shape)


def _shadow_solid(face: Face, direction: Vector, reach: float):
    from .three_d import Solid

    return Solid(SolidNode(_column(face, direction.normalized(), reach)))


def _as_one_shape(faces: ShapeList[Face]) -> Shape:
    from .composite import Compound

    return Compound(CompoundNode([f.wrapped for f in faces]))


def _shadows(faces: ShapeList[Face], direction: Vector, reach: float) -> list[Shape]:
    return [_shadow_solid(face, direction, reach) for face in faces]


def visible_regions(profile: Face, target: Shape, direction: VectorLike) -> ShapeList[Face]:
    viewer = Viewer.along(direction)
    assert viewer.direction is not None
    front = visible_faces(target, viewer)
    if not front:
        return ShapeList()
    regions = _project_profile_by_extrusion(profile, _as_one_shape(front), viewer.direction)
    faces = ShapeList(face for region in regions for face in region.faces())
    reach = find_max_dimension([profile, target]) * 2 + 1.0
    shadows = _shadows(faces, viewer.direction, reach)
    kept: ShapeList[Face] = ShapeList()
    for index, face in enumerate(faces):
        others = [shadow for other, shadow in enumerate(shadows) if other != index]
        remain: Shape = face.cut(*others) if others else face
        kept.extend(piece for piece in remain.faces() if piece.area > TOLERANCE)
    return kept.sort_by(Axis(profile.center(), viewer.direction))


def visible_curves(curve: Wire, target: Shape, direction: VectorLike) -> ShapeList[Wire]:
    viewer = Viewer.along(direction)
    assert viewer.direction is not None
    front = visible_faces(target, viewer)
    if not front:
        return ShapeList()
    pieces = [
        piece
        for piece in curve.project_to_shape(_as_one_shape(front), direction=viewer.direction)
        if (piece.center() - curve.center()).dot(viewer.direction) >= 0
    ]
    reach = find_max_dimension([curve, target]) * 2 + 1.0
    shadows = _shadows(front, viewer.direction, reach)
    kept_edges: list[Edge] = []
    for edge in (edge for piece in pieces for edge in piece.edges()):
        middle = edge.position_at(0.5)
        distances = [face.distance_to(middle) for face in front]
        host = distances.index(min(distances))
        others = [shadow for index, shadow in enumerate(shadows) if index != host]
        remain: Shape = edge.cut(*others) if others else edge
        kept_edges.extend(piece for piece in remain.edges() if piece.length > TOLERANCE)
    return ShapeList(Wire.combine(kept_edges)) if kept_edges else ShapeList()


def silhouette_on_plane(shape: Shape, plane: Plane) -> ShapeList[Face]:
    """The silhouette of ``shape`` on ``plane``: the faces that look toward the plane, projected onto it and
    fused"""
    Face = _face_cls()
    above = plane.to_local_coords(shape.center()).Z > 0
    direction = -plane.z_dir if above else plane.z_dir
    front = visible_faces(shape, Viewer.along(direction))
    if not front:
        return ShapeList()
    footprint = plane.to_local_coords(shape).bounding_box(optimal=False)
    depth = footprint.min.Z - 1 if above else footprint.max.Z + 1
    half_width, half_height = footprint.size.X + 0.5, footprint.size.Y + 0.5
    screen = plane.from_local_coords(
        Face.make_rect(2 * half_width, 2 * half_height).moved(
            Location((footprint.center().X, footprint.center().Y, depth))
        )
    )
    flat = [
        face
        for fragment in front
        for region in _project_profile_by_extrusion(fragment, screen, direction)
        for face in region.faces()
    ]
    if not flat:
        return ShapeList()
    union = flat[0].fuse(*flat[1:]).clean() if len(flat) > 1 else flat[0]
    return union.moved(Location(plane.z_dir * -depth)).faces()


def face_shadow(face: Face, screen: Face, direction: Vector) -> ShapeList[Face]:
    if face.is_planar is not None:
        fragments: list[Face] = [face]
    else:
        pieces, _ = split_by_silhouette(face, Viewer.along(direction))
        fragments = list(pieces.faces())
    sp = Plane(screen)

    def on_screen(fragment: Face) -> bool:
        # a planar face lying on the screen is its own shadow (OCCT's projection lands it on itself)
        if fragment.is_planar is None:
            return False
        n = fragment.normal_at(fragment.center())
        return abs(abs(n.dot(sp.z_dir)) - 1) < 1e-9 and abs(sp.to_local_coords(fragment.center()).Z) < 1e-7

    shadows = [
        piece
        for fragment in fragments
        if not _edge_on(fragment, direction)
        for piece in ([fragment] if on_screen(fragment) else fragment.project_to_shape(screen, direction).faces())
    ]
    if len(shadows) > 1:
        return shadows[0].fuse(*shadows[1:]).clean().faces()
    return ShapeList(shadows)


def _shadows_of(edges, plane: Plane, direction: Vector, drop_slits: bool = False) -> list[Edge]:
    """The shadows edges cast on a plane along a direction (ICadKernel curve_shadows: exact affine images)"""
    from build123d._knodes import EdgeNode

    curves = [_pieces(e) for e in edges]
    out = _native.curve_shadows(_nk(), curves, tuple(plane.origin), tuple(plane.x_dir), tuple(plane.z_dir),
                                tuple(Vector(direction).normalized()), drop_slits)
    return [Edge(EdgeNode([(k, list(v)) for k, v in pieces])) for pieces in out if pieces]


def curve_shadow(edge: Edge, plane: Plane, direction: Vector) -> list[Edge]:
    """The shadow an edge casts on a plane along a direction (an exact affine projection of its curve)"""
    return _shadows_of([edge], plane, direction)

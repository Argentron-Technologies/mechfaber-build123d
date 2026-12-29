"""
Sheet Metal Utilities

name: sheet_utils.py
by:   Gumyr
date: September 3rd 2026

desc:
    This module defines shared sheet-metal parameters, calculations, and
    low-level surface development utilities.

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


backend note:
    Upstream's development of faces (pcurves, ShapeFix, sewing) is OCCT; this
    backend develops on the active kernel (see the Development section and
    build123d._sheet_kernel). The parameters, formulas and records are
    upstream's unchanged.

"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from math import radians
from typing import TYPE_CHECKING, Generic, NamedTuple, TypeVar

from mechfaber_cad_kernel import _native

from build123d import _sheet_kernel as sk
from build123d.build_enums import GeomType, SheetSurface
from build123d.geometry import TOLERANCE, Location, Plane, Vector
from build123d.topology import uv_write as uw
from build123d.topology.one_d import Edge

if TYPE_CHECKING:
    from build123d.topology.two_d import Face, Shell

__all__ = ["FaceMap", "SheetMetalParameters", "UnfoldOutput", "UnfoldedFace"]

T = TypeVar("T")


class FaceMap(dict[int, T], Generic[T]):
    """A dict looked up by Face.

    The key is the face's underlying kernel shape, so a face found again with
    ``faces()`` matches the entry made for it, wherever the shell has been
    moved to and whichever way the face is oriented. An operation that
    rebuilds faces - a boolean, ``clean``, ``mirror``, ``scale`` - gives them
    new kernel shapes, so look faces up before doing any of that. A deep copy
    of the map keeps the keys, so it matches the shell it was made for or a
    shallow copy of it, not a deep copy of the shell. Iterating the map gives
    the keys; iterate ``values()`` for the entries.
    """

    @staticmethod
    def key(face: Face) -> int:
        """The key a face is stored under"""
        return hash(sk.face_key(face))

    def __getitem__(self, face: Face) -> T:  # type: ignore[override]
        return super().__getitem__(self.key(face))

    def __setitem__(self, face: Face, value: T) -> None:  # type: ignore[override]
        super().__setitem__(self.key(face), value)

    def __contains__(self, face: object) -> bool:
        try:
            return super().__contains__(self.key(face))  # type: ignore[arg-type]
        except AttributeError:
            return False

    def get(self, face: Face, default=None):  # type: ignore[override]
        """The entry for a face, or ``default`` when it has none"""
        return super().get(self.key(face), default)

    def __reduce__(self):
        # copy, deepcopy and pickle rebuild a dict subclass by assigning each
        # item through __setitem__, which expects a Face, not a stored key.
        # Rebuilding from a plain dict fills the map without going through it.
        return (self.__class__, (dict(dict.items(self)),))


@dataclass(frozen=True)
class UnfoldedFace:
    """What a face of a flat pattern developed from.

    A flat is developed as it is, and only ``sheet_face`` says anything. A
    bend is a cylinder developed into a strip, and the rest describes the
    bend the press brake has to put back: the angle, the inside radius, the
    neutral radius the strip's width was taken at, the bend line through the
    middle of the strip, and which way the sheet folds as the blank lies on
    ``Plane.XY``.

    Args:
        sheet_face (Face): the face of the folded sheet, in 3D, that this face
            of the pattern is the development of
        is_bend (bool): the sheet face is a cylinder
        angle (float): bend angle in degrees. 0 for a flat.
        inside_radius (float): physical inside radius of the bend. 0 for a flat.
        neutral_radius (float): the radius the bend was developed at. 0 for
            a flat.
        bend_line (Edge | None): the centre line of the strip, on the flat
            pattern, spanning the material from end to end; a hole across the
            bend does not interrupt it. None for a flat.
        up (bool): the bend folds toward +Z of the flat pattern. False for a
            flat.
    """

    sheet_face: Face
    is_bend: bool
    angle: float = 0.0
    inside_radius: float = 0.0
    neutral_radius: float = 0.0
    bend_line: Edge | None = None
    up: bool = False


@dataclass
class _Development:
    """An :class:`UnfoldedFace` before its sheet face is wrapped: the kernel
    face of the folded sheet and the bend fields. Unfolding works on kernel
    shapes throughout; :meth:`~topology.Shell.unfold` makes the Faces."""

    source: Face
    is_bend: bool
    angle: float = 0.0
    inside_radius: float = 0.0
    neutral_radius: float = 0.0
    bend_line: Edge | None = None
    up: bool = False

    def unfolded(self, sheet_face: Face) -> UnfoldedFace:
        """The record for the user, with the sheet face wrapped"""
        return UnfoldedFace(
            sheet_face,
            self.is_bend,
            self.angle,
            self.inside_radius,
            self.neutral_radius,
            self.bend_line,
            self.up,
        )


class UnfoldOutput(NamedTuple):
    """What unfolding a sheet gives back: the flat pattern and, for each of
    its faces, what it developed from.

    ``flat, face_map = sheet.unfold(parameters)`` unpacks it, and the fields
    are there by name too.

    Args:
        flat (Shell): the flat pattern on ``Plane.XY``
        face_map (FaceMap[UnfoldedFace]): looked up by a face of ``flat``
    """

    flat: Shell
    face_map: FaceMap[UnfoldedFace]


# The smallest inside radius a bend is modelled with. A fold with no gap, such
# as a flat hem, would otherwise have an inside radius of zero and legs lying
# on one another, which neither a surface nor a solid can represent. See the
# hem documentation for what this looks like on the finished part.
MIN_BEND_RADIUS = 1e-3

# How far from parallel the normals of two faces may be at their shared edge
# before the fold between them counts as a kink rather than a tangent join:
# the length of the normals' cross product, the sine of the angle between
# them, so about 0.006 degrees.
TANGENT_TOLERANCE = 1e-4


@dataclass(frozen=True)
class SheetMetalParameters:
    """Parameters relating a reference shell to its physical material.

    Args:
        thickness: Sheet material thickness.
        bend_radius: Default physical inside bend radius. When omitted, the
            sheet thickness is used.
        k_factor: Neutral-axis position from the locally concave material
            surface, from 0 to 1. Defaults to 0.5.
        sheet_surface: Reference surface represented by the shell. Defaults to
            ``SheetSurface.INSIDE``.
    """

    thickness: float
    bend_radius: float | None = None
    k_factor: float = 0.5
    sheet_surface: SheetSurface = SheetSurface.INSIDE

    def __post_init__(self):
        """Validate sheet-metal parameters."""
        if self.thickness <= 0:
            raise ValueError("thickness must be positive")
        if self.bend_radius is not None and self.bend_radius < 0:
            raise ValueError("bend_radius can't be negative")
        if not 0.0 <= self.k_factor <= 1.0:
            raise ValueError("k_factor must be between 0 and 1")
        if not isinstance(self.sheet_surface, SheetSurface):
            raise TypeError("sheet_surface must be a SheetSurface")

    @property
    def resolved_bend_radius(self) -> float:
        """Default inside bend radius, using thickness when unspecified."""
        return self.thickness if self.bend_radius is None else self.bend_radius


def material_offsets(parameters: SheetMetalParameters) -> tuple[float, float]:
    """Return signed inside and outside offsets from a reference shell."""
    thickness = parameters.thickness
    if parameters.sheet_surface == SheetSurface.INSIDE:
        return 0.0, -thickness
    if parameters.sheet_surface == SheetSurface.OUTSIDE:
        return thickness, 0.0
    if parameters.sheet_surface == SheetSurface.MID:
        return thickness / 2, -thickness / 2
    return (
        parameters.k_factor * thickness,
        -(1 - parameters.k_factor) * thickness,
    )


def surface_offset(parameters: SheetMetalParameters, positive_bend: bool) -> float:
    """How far the reference surface sits from the inside face of a bend.

    The inside of a bend is the face of the sheet nearer the bend's axis, which
    is one face for a positive bend and the other for a negative one. The
    reference surface is a fixed layer of the sheet, so its distance from the
    inside face depends on which way the sheet is bent: the ``NEUTRAL`` surface
    sits k·t from the inside of a positive bend and (1 - k)·t from the inside
    of a negative one.
    """
    thickness = parameters.thickness
    if parameters.sheet_surface == SheetSurface.MID:
        return thickness / 2
    if parameters.sheet_surface == SheetSurface.NEUTRAL:
        k_factor = parameters.k_factor
        return (k_factor if positive_bend else 1 - k_factor) * thickness
    if parameters.sheet_surface == SheetSurface.INSIDE:
        return 0.0 if positive_bend else thickness
    return thickness if positive_bend else 0.0


def reference_radius(
    inside_radius: float,
    parameters: SheetMetalParameters,
    bend_angle: float,
) -> float:
    """Convert a physical inside radius to a reference-surface radius."""
    offset = surface_offset(parameters, bend_angle > 0)
    return max(inside_radius + offset, MIN_BEND_RADIUS)


def neutral_radius(
    source_radius: float,
    parameters: SheetMetalParameters,
    positive_bend: bool,
) -> float:
    """The neutral radius of a bend, from the radius of its reference face.

    The neutral fibre - the layer of the sheet whose length a bend leaves
    unchanged - lies k·t from the inside face whichever way the sheet is bent,
    since the k-factor is defined from the compressed side. The reference face
    is a fixed layer of the sheet, so the neutral fibre is found from it by
    going back to the inside face first.
    """
    inside_radius = source_radius - surface_offset(parameters, positive_bend)
    radius = inside_radius + parameters.k_factor * parameters.thickness
    if radius <= 0:
        raise ValueError("Sheet parameters produce a non-positive neutral radius")
    return radius


def bend_allowance(
    inside_radius: float, bend_angle: float, parameters: SheetMetalParameters
) -> float:
    """The length of flat sheet a bend consumes: the arc of its neutral fibre.

    This is what ``bend`` takes out of the blank and what ``unfold`` gives
    back, and it does not depend on which surface the shell is drawn at.
    """
    neutral = inside_radius + parameters.k_factor * parameters.thickness
    return radians(abs(bend_angle)) * neutral




# ---------------------------------------------------------------------------
# Development (backend): upstream reads each edge's pcurve on its face and
# builds the flat face through OCCT; here a planar face is moved rigidly onto
# Plane.XY (exact), and a cylindrical face is mapped point by point, x the
# arc length round the axis at the development radius and y the distance
# along it: straight lines and circles of the cylinder come out exactly as
# lines, other edges (a cut across a bend) as splines through the mapped
# points. Kernel shapes are build123d Faces and Edges throughout; functions
# that took a TopoDS shape upstream take a Shape or its ``wrapped`` node.
# ---------------------------------------------------------------------------

_SAMPLES = 24


def _as_face(face) -> Face:
    from build123d.topology import Face as _Face  # pylint: disable=import-outside-toplevel

    return face if isinstance(face, _Face) else _Face(face)


def _as_edge(edge) -> Edge:
    return edge if isinstance(edge, Edge) else Edge(edge)


@dataclass
class _DevelopedFace:
    """A developed face, its source-edge provenance and where it was placed.

    ``placement`` takes the face from the frame it was developed in, where a
    cylinder's x is the arc length around it and y the distance along it, to
    where it lies in the flat pattern. ``edges`` maps the key of each source
    edge (``sheet_utils._key``) to (source edge as the face walks it,
    developed edge).
    """

    face: Face
    edges: dict
    placement: Location = field(default_factory=Location)


def _key(edge) -> tuple:
    """The key an edge is stored under in a development's map"""
    return sk.edge_key(edge)


class _Mapping:
    """A face's development map: planar (a rigid move) or cylindrical: x the arc
    length round the axis at ``radius`` (signed by which way the face faces), y
    the distance along it - the kernel's develop_edges through the affine map
    u = x / (sign radius), v = y on the cylinder as a surface value"""

    def __init__(self, face: Face, radius: float | None = None):
        self.face = face
        if face.geom_type == GeomType.PLANE:
            self.kind = "plane"
            self.frame = sk.plane_frame(face)
            self.inverse = self.frame.location.inverse()
            return
        if face.geom_type != GeomType.CYLINDER:
            raise ValueError("unfold only supports planes and cylinders")
        self.kind = "cylinder"
        axis = sk.cylinder_axis(face)
        self.origin, self.direction = axis.position, axis.direction.normalized()
        center = face.center()
        radial = center - self.origin
        radial = radial - self.direction * radial.dot(self.direction)
        if radial.length < 1e-9:  # a closed tube: any reference will do
            radial = Vector(1, 0, 0) - self.direction * self.direction.X
            if radial.length < 1e-9:
                radial = Vector(0, 1, 0) - self.direction * self.direction.Y
        self.ref = radial.normalized()
        self.side = self.direction.cross(self.ref)
        self.surface_radius = face.radius
        self.radius = self.surface_radius if radius is None else radius
        point = self.origin + self.ref * self.surface_radius
        normal = sk.face_normal_at(face, point)
        self.sign = 1.0 if normal.dot(self.ref) > 0 else -1.0

    def _surface(self) -> tuple:
        return (2, [*self.origin, *self.ref, *self.side, self.surface_radius], True)

    def loop_thetas(self, loops) -> list[tuple[float, float]]:
        """(theta, v) along every loop's edges, theta running on continuously
        round each loop (the kernel's surface_uv)"""
        out = []
        for loop in loops:
            points = [tuple(edge.position_at(i / _SAMPLES)) for edge in loop for i in range(_SAMPLES + 1)]
            uv = _native.FlatFrame.surface_uv(sk.kb_.NK(), self._surface(), points, near=(0.0, 0.0), chain=True)
            out.extend((float(u), float(v)) for u, v in uv)
        return out

    def edges(self, loops) -> list[list[Edge]]:
        """The development of each loop's edges, running the same way; theta
        runs on round a loop, so a seam is two edges a turn apart"""
        if self.kind == "plane":
            return [[edge.moved(self.inverse) for edge in loop] for loop in loops]
        frame = uw.kernel_frame(self._surface(), (1.0 / (self.sign * self.radius), 0.0, 0.0, 0.0, 1.0, 0.0))
        return uw.develop(frame, loops, 0.0, _SAMPLES)


def _uv_topods_edge(source_face, source_edge, xy_surface=None) -> Edge:
    """Develop an edge of a face onto Plane.XY, running the way it was given"""
    del xy_surface
    return _Mapping(_as_face(source_face)).edges([[_as_edge(source_edge)]])[0][0]


def _edges_match(first, second, reverse: bool = False) -> bool:
    """Compare edge geometry by sampling, optionally in reverse order."""
    first, second = _as_edge(first), _as_edge(second)
    return all(
        (first.position_at(position) - second.position_at(1.0 - position if reverse else position)).length
        <= TOLERANCE
        for position in (0.0, 0.25, 0.5, 0.75, 1.0)
    )


def _uv_topods_face_with_map(source_face, radius: float | None = None) -> tuple[Face, dict]:
    """Develop a face onto Plane.XY (a cylinder at ``radius``, by default its
    own) and map each of its edges to the developed face's edge"""
    from build123d.topology import Face as _Face, Wire  # pylint: disable=import-outside-toplevel

    face = _as_face(source_face)
    mapping = _Mapping(face, radius)
    loops = sk.oriented_edges(face)
    preliminary: dict = {}
    wires = []
    for loop, developed in zip(loops, mapping.edges(loops)):
        for source_edge, uv_edge in zip(loop, developed):
            preliminary[_key(source_edge)] = (source_edge, uv_edge)
        wires.append(Wire(developed))
    if mapping.kind == "plane":
        uv_face = face.moved(mapping.inverse)
    else:
        uv_face = _Face(wires[0], wires[1:])
    if uv_face.normal_at(uv_face.center()).Z < 0:
        uv_face = -uv_face

    actual: dict = {}
    available = list(uv_face.edges())
    for source_key, (source_edge, preliminary_edge) in preliminary.items():
        matches = []
        for candidate in available:
            if _edges_match(candidate, preliminary_edge):
                matches.append((candidate, False))
            elif _edges_match(candidate, preliminary_edge, reverse=True):
                matches.append((candidate, True))
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one assembled UV edge for each source edge, "
                f"found {len(matches)}"
            )
        actual_edge, reverse = matches[0]
        actual[source_key] = (source_edge, actual_edge.reversed() if reverse else actual_edge)
        available.remove(actual_edge)
    return uv_face, actual


def is_positive_bend(face) -> bool:
    """Return whether a cylindrical face bends toward its oriented normal."""
    face = _as_face(face)
    axis = sk.cylinder_axis(face)
    surface_point = face.center()
    rel = surface_point - axis.position
    radial = rel - axis.direction * rel.dot(axis.direction)
    point = axis.position + axis.direction * rel.dot(axis.direction) + radial.normalized() * face.radius
    return sk.face_normal_at(face, point).dot(radial) < 0


def _develop_face(source_face, sheet_parameters: SheetMetalParameters | None) -> _DevelopedFace:
    """Create a metric XY development of a planar or cylindrical source face."""
    face = _as_face(source_face)
    radius = None
    if face.geom_type == GeomType.CYLINDER and sheet_parameters is not None:
        radius = neutral_radius(face.radius, sheet_parameters, is_positive_bend(face))
    flat_face, edge_map = _uv_topods_face_with_map(face, radius)
    return _DevelopedFace(flat_face, edge_map)


def _ordered_developed_edge_points(edge_record, reference_edge) -> tuple[Vector, Vector]:
    """Return developed endpoints ordered like a source edge occurrence."""
    source_edge, developed_edge = _as_edge(edge_record[0]), _as_edge(edge_record[1])
    reference = _as_edge(reference_edge)
    reference_start = reference.position_at(0)
    if (source_edge.position_at(0) - reference_start).length <= TOLERANCE:
        return developed_edge.position_at(0), developed_edge.position_at(1)
    if (source_edge.position_at(1) - reference_start).length <= TOLERANCE:
        return developed_edge.position_at(1), developed_edge.position_at(0)
    raise ValueError("Unable to associate shared-edge endpoints")


def _move_developed_face(developed: _DevelopedFace, placement: Location) -> _DevelopedFace:
    """Rigidly place a developed face and all of its mapped edges."""
    return _DevelopedFace(
        _as_face(developed.face).moved(placement),
        {
            source_key: (source_edge, _as_edge(developed_edge).moved(placement))
            for source_key, (source_edge, developed_edge) in developed.edges.items()
        },
        placement * developed.placement,
    )


def _face_normal(face) -> Vector:
    face = _as_face(face)
    return face.normal_at(face.center())


def _place_adjacent_developed_face(parent: _DevelopedFace, child: _DevelopedFace, shared_edge) -> _DevelopedFace:
    """Place a child against its parent along their shared source edge."""
    edge_key = _key(shared_edge)
    try:
        parent_edge_record = parent.edges[edge_key]
        child_edge_record = child.edges[edge_key]
    except KeyError as exc:
        raise ValueError("A shared source edge is missing from a developed-face map") from exc

    parent_start, parent_end = _ordered_developed_edge_points(parent_edge_record, shared_edge)
    child_start, child_end = _ordered_developed_edge_points(child_edge_record, shared_edge)
    child_frame = Plane(origin=child_start, x_dir=child_end - child_start, z_dir=_face_normal(child.face))

    def candidate(parent_normal: Vector) -> _DevelopedFace:
        parent_frame = Plane(origin=parent_start, x_dir=parent_end - parent_start, z_dir=parent_normal)
        placement = parent_frame.location * child_frame.location.inverse()
        return _move_developed_face(child, placement)

    placed = candidate(_face_normal(parent.face))
    # the child belongs on the far side of the shared edge from the parent
    parent_side = sk.material_side(parent.face, parent_edge_record[1])
    child_side = sk.material_side(placed.face, placed.edges[edge_key][1])
    if parent_side.dot(child_side) >= 0:
        placed = candidate(-_face_normal(parent.face))
    placed_start, placed_end = _ordered_developed_edge_points(placed.edges[edge_key], shared_edge)
    if (placed_start - parent_start).length > TOLERANCE or (placed_end - parent_end).length > TOLERANCE:
        raise ValueError("Unable to align adjacent developed faces")
    return placed


def _sew_developed_faces(faces: list) -> tuple[Shell, list[Face]]:
    """Sew the placed developments into the flat shell, and the face of the
    shell each given face became, in the order given."""
    faces = [_as_face(f) for f in faces]
    if len(faces) == 1:
        shell = sk.make_shell(faces)
        return shell, list(shell.faces())
    groups = sk.sew(faces, TOLERANCE)
    if len(groups) != 1 or not groups[0].faces() or len(groups[0].faces()) != len(faces):
        raise ValueError("the faces do not sew into one connected shell")
    shell = sk.make_shell([groups[0]]) if groups[0].__class__.__name__ == "Face" else groups[0]
    sewn = list(shell.faces())
    became = []
    for face in faces:
        center, area = face.center(), face.area
        best = min(sewn, key=lambda f: (f.center() - center).length + abs(f.area - area))
        became.append(best)
    return shell, became


def _flat_is_valid(shell) -> bool:
    """Is a flat pattern a valid shell? (upstream: BRepCheck_Analyzer)"""
    return shell.is_valid


def _folds_up(sheet_face, placed: _DevelopedFace) -> bool:
    """Does a bend fold toward +Z as its development lies in the flat pattern?

    The development keeps, for every edge, which way the edge runs and which
    side of it the material is on, so the two together give a handedness
    that is the same on the cylinder and on the flat. On the cylinder it is
    read against the direction toward the axis, the side the sheet folds
    to; on the flat it is read against +Z. The bend folds up when they agree.
    """
    sheet_face = _as_face(sheet_face)
    records = list(placed.edges.values())
    for record in records:
        if _as_edge(record[0]).geom_type == GeomType.LINE:
            break
    else:
        record = records[0]
    source_edge, developed_edge = _as_edge(record[0]), _as_edge(record[1])
    source_start, source_end = source_edge.position_at(0), source_edge.position_at(1)
    developed_start, developed_end = _ordered_developed_edge_points(record, source_edge)
    source_hand = (source_end - source_start).cross(sk.material_side(sheet_face, source_edge))
    flat_hand = (developed_end - developed_start).cross(sk.material_side(placed.face, developed_edge))
    axis = sk.cylinder_axis(sheet_face)
    edge_middle = (source_start + source_end) / 2
    axis_point = axis.position + axis.direction * ((edge_middle - axis.position).dot(axis.direction))
    return (source_hand.dot(axis_point - edge_middle) > 0) == (flat_hand.Z > 0)


def _unfolded_face(source_face, placed: _DevelopedFace, sheet_parameters: SheetMetalParameters | None) -> _Development:
    """The record of a face of the flat pattern: a flat as it is, a bend with
    its angle, radii, bend line and direction."""
    source_face = _as_face(source_face)
    if source_face.geom_type != GeomType.CYLINDER:
        return _Development(source_face, is_bend=False)

    radius = source_face.radius
    positive = is_positive_bend(source_face)
    if sheet_parameters is None:
        inside_radius = neutral = radius
    else:
        inside_radius = radius - surface_offset(sheet_parameters, positive)
        neutral = neutral_radius(radius, sheet_parameters, positive)

    mapping = _Mapping(source_face, neutral)
    thetas, vs = zip(*mapping.loop_thetas(sk.oriented_edges(source_face)))
    u_min, u_max, v_min, v_max = min(thetas), max(thetas), min(vs), max(vs)
    x_middle = mapping.sign * neutral * (u_min + u_max) / 2

    # the line is one physical bend line: it spans the material from the first
    # point it meets to the last, ends that are not square or are notched are
    # trimmed, while a hole across the bend interrupts the strip but not the line
    unplaced = _move_developed_face(placed, placed.placement.inverse())
    crossings = []
    for _, developed_edge in unplaced.edges.values():
        developed_edge = _as_edge(developed_edge)
        points = [developed_edge.position_at(i / _SAMPLES) for i in range(_SAMPLES + 1)]
        for a, b in zip(points, points[1:]):
            if (a.X - x_middle) * (b.X - x_middle) <= 0 and abs(a.X - b.X) > 1e-12:
                t = (x_middle - a.X) / (b.X - a.X)
                crossings.append(a.Y + t * (b.Y - a.Y))
            elif abs(a.X - x_middle) <= 1e-9:
                crossings.append(a.Y)
    if crossings:
        v_min, v_max = min(crossings), max(crossings)
    bend_line = Edge.make_line((x_middle, v_min, 0), (x_middle, v_max, 0)).moved(placed.placement)

    return _Development(
        source_face,
        is_bend=True,
        angle=math.degrees(u_max - u_min),
        inside_radius=inside_radius,
        neutral_radius=neutral,
        bend_line=bend_line,
        up=_folds_up(source_face, placed),
    )


def _require_tangent(edge, first, second):
    """Refuse a fold with no bend in it.

    Unfolding develops bends; two faces meeting along an edge at an angle,
    with no cylindrical bend between them, would be hinged there and the
    pattern would come out short by the allowance a real bend consumes, with
    no bend recorded for the fold. The faces' normals at the edge must be
    parallel, in either orientation.

    Raises:
        ValueError: the faces meet at an angle along the edge
    """
    middle = _as_edge(edge).position_at(0.5)
    faces = [_as_face(first), _as_face(second)]
    kinds = [face.geom_type for face in faces]
    normals = [sk.face_normal_at(face, middle) for face in faces]
    if normals[0].cross(normals[1]).length < TANGENT_TOLERANCE:
        return
    angle = math.degrees(math.acos(min(1.0, abs(normals[0].dot(normals[1])))))
    at = tuple(round(coordinate, 3) for coordinate in middle)
    if all(kind == GeomType.PLANE for kind in kinds):
        what = f"joins two flats at {angle:.4g}° with no bend between them"
    else:
        what = f"joins a flat to a bend {angle:.4g}° off its tangent"
    raise ValueError(
        f"unfold develops bends, and the edge at {at} {what}: give the fold a bend radius"
    )


def _unfold_shell(shell, sheet_parameters: SheetMetalParameters | None) -> tuple[Shell, list[tuple[Face, _Development]]]:
    """Develop a planar/cylindrical shell onto the XY plane.

    Returns the flat shell and, for each of its faces, that face with what it
    developed from.
    """
    from build123d.topology import Shell as _Shell  # pylint: disable=import-outside-toplevel

    if sheet_parameters is not None and not isinstance(sheet_parameters, SheetMetalParameters):
        raise TypeError("sheet_parameters must be a SheetMetalParameters")

    shell = shell if isinstance(shell, _Shell) else _Shell(shell)
    if not shell.is_empty and shell.wrapped.kind == "compound" and len(shell.faces()) > 1:
        # upstream's Shell(faces) sews them; the backend's holds them apart
        groups = sk.sew(shell.faces())
        if len(groups) == 1 and groups[0]._dim == 2:  # pylint: disable=protected-access
            shell = groups[0] if isinstance(groups[0], _Shell) else sk.make_shell([groups[0]])
    source_faces = list(shell.faces()) if not shell.is_empty else []
    if not source_faces:
        raise ValueError("unfold requires a non-empty Shell")
    if not all(face.geom_type in (GeomType.PLANE, GeomType.CYLINDER) for face in source_faces):
        raise ValueError("unfold only supports planes and cylinders")
    planar_faces = [face for face in source_faces if face.geom_type == GeomType.PLANE]
    if not planar_faces:
        raise ValueError("unfold requires at least one planar face")

    faces_by_key = {sk.face_key(face): face for face in source_faces}
    adjacency: dict = {key: [] for key in faces_by_key}
    for edge in shell.edges():
        connected_by_key = {}
        for face in sk.connected_faces(edge, shell):
            face = _as_face(face)
            connected_by_key[sk.face_key(face)] = face
        connected = list(connected_by_key.values())
        if len(connected) > 2:
            raise ValueError("unfold doesn't support non-manifold edges")
        if len(connected) == 2:
            _require_tangent(edge, connected[0], connected[1])
            first_key, second_key = (sk.face_key(face) for face in connected)
            adjacency[first_key].append((second_key, edge))
            adjacency[second_key].append((first_key, edge))

    developments = {key: _develop_face(face, sheet_parameters) for key, face in faces_by_key.items()}

    root_key = sk.face_key(max(planar_faces, key=lambda f: f.area))
    placed = {root_key: developments[root_key]}
    queue = deque([root_key])
    while queue:
        parent_key = queue.popleft()
        for child_key, shared_edge in adjacency[parent_key]:
            if child_key not in placed:
                placed[child_key] = _place_adjacent_developed_face(
                    placed[parent_key], developments[child_key], shared_edge
                )
                queue.append(child_key)
                continue
            edge_key = _key(shared_edge)
            parent_points = _ordered_developed_edge_points(placed[parent_key].edges[edge_key], shared_edge)
            child_points = _ordered_developed_edge_points(placed[child_key].edges[edge_key], shared_edge)
            if any((p - c).length > TOLERANCE for p, c in zip(parent_points, child_points)):
                raise ValueError(
                    "The sheet contains a cycle that requires a cut before "
                    "unfolding. Faces that meet along an edge are sewn "
                    "together, so walls touching at a corner close one."
                )

    if len(placed) != len(source_faces):
        raise ValueError("The Shell contains disconnected face groups")

    keys = list(placed)
    result, flat_faces = _sew_developed_faces([placed[key].face for key in keys])
    if not _flat_is_valid(result):
        raise ValueError("Unfolding produced an invalid flat Shell")

    unfolded = [
        (flat_face, _unfolded_face(faces_by_key[key], placed[key], sheet_parameters))
        for key, flat_face in zip(keys, flat_faces)
    ]
    return result, unfolded


# the backend Shell gets upstream's sheet methods (see build123d._sheet_kernel)
sk.install()

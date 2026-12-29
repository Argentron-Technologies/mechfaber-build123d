"""
build123d topology

name: three_d.py
by:   Gumyr (upstream); faber backend rewrite of the kernel-facing parts

desc:
    Solid: a kernel body held as a fork body (topology/_kbody.py). Primitives, extrusions, revolutions, sweeps and lofts are
    the active kernel's (ICadKernel); fillet and chamfer take build123d edge selections back to the
    body's edge indices (by provenance, else by geometry) and grow them into tangent chains as OCCT does.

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
from collections.abc import Callable, Iterable
from typing import Any, overload

from typing_extensions import deprecated

from build123d._knodes import CompoundNode, Node, ShellNode, SolidNode
from build123d.build_enums import CenterOf, GeomType, Kind, Transition, Unit, Until
from build123d.geometry import (
    Axis,
    BoundBox,
    Color,
    Location,
    OrientedBoundBox,
    Plane,
    Vector,
    VectorLike,
)

from . import _bridge as kb_
from . import _kgeom as kg
from .one_d import Edge, Mixin1D, Wire
from .history import ShapeHistory
from .shape_core import _CLS, Joint, Shape, ShapeList, _leaves, _result
from .two_d import Face, Mixin2D, Shell
from .zero_d import Vertex


class DraftAngleError(RuntimeError):
    """Solid.draft custom exception"""

    def __init__(self, message, face=None, problematic_shape=None):
        super().__init__(message)
        self.face = face
        self.problematic_shape = problematic_shape


# ----------------------------------------------------------------------------- helpers


def _place(body: Any, plane: Plane) -> SolidNode:
    """A body built at the origin, placed on a plane"""
    t = Location(plane).wrapped.Transformation()
    P = kb_.Part(body)
    if not kb_.is_identity(t):
        P = kb_.transform_body(P, kb_.row4(t))
    return SolidNode(P)


def _call(op: str, fn, *args):
    try:
        return fn(*args)
    except kb_.KernelError as e:
        raise kb_.refused(op, e) from None


def _solid_leaves(node: Node) -> list[SolidNode]:
    return [l for l in _leaves(node) if l.kind == "solid"]


def _bodies_result(bodies: list[Any]) -> Solid | Any:
    """A Solid for one solid, else a Part of the solids (upstream's _make_3d_result)"""
    nodes = [SolidNode(p) for b in bodies for p in kb_.body_solids(b if isinstance(b, kb_.Part) else kb_.Part(b))]
    if len(nodes) == 1:
        return Solid(nodes[0])
    return _CLS["Part"]([Solid(n) for n in nodes])


def _section_loops(section) -> list:
    """Kernel curve data of a face's or a closed wire's loops (outer first)"""
    if isinstance(section, Face):
        return kb_.face_loop_pieces(section.wrapped)
    if isinstance(section, (Wire, Edge)):
        return [section._curve().data()]
    raise TypeError(f"Unsupported section {type(section).__name__}")


def _profile_wires(section: Face | Wire, inner_wires=None) -> tuple[Wire, list[Wire]]:
    if isinstance(section, Face):
        return section.outer_wire(), list(section.inner_wires())
    if isinstance(section, Edge):
        section = Wire([section])
    return section, list(inner_wires or [])


def _check_sweep_profile(profile: Wire | Face) -> None:
    """Refuse a sweep profile that has a degenerate edge (the boundary of a sphere or cone face, which
    has a side collapsed to a point at its pole or apex), as upstream does."""
    faces = [profile] if isinstance(profile, Face) else []
    src = getattr(profile, "topo_parent", None)
    if not faces and isinstance(src, Face):
        faces = [src]
    for f in faces:
        if f.geom_type in (GeomType.SPHERE, GeomType.CONE) or not f.is_planar:
            rec = f._rec()
            if rec.kind in ("sphere", "cone") or f.geom_type in (GeomType.SPHERE, GeomType.CONE):
                raise ValueError(
                    "A sweep profile can't have a degenerate edge, as the boundary "
                    "of a sphere or cone face has at its pole or apex. Sweep a "
                    "planar profile."
                )
    if isinstance(profile, (Wire, Edge)):
        srcs = set()
        for e in profile._edge_nodes():
            # a loop that runs up a seam and back down it closes on a pole or an apex (the kernel keeps no
            # degenerate edge there): the boundary of a sphere or cone face
            key = (id(e.src[0]), e.src[1]) if e.src is not None else None
            twice = key is not None and key in srcs
            if key is not None:
                srcs.add(key)
            if e.length < 1e-12 or twice:
                raise ValueError(
                    "A sweep profile can't have a degenerate edge, as the boundary "
                    "of a sphere or cone face has at its pole or apex. Sweep a "
                    "planar profile."
                )


def _degenerate_outer(face: Face) -> bool:
    """A sphere or cone face: its boundary closes on a pole or an apex"""
    return face.geom_type in (GeomType.SPHERE, GeomType.CONE) and not face.is_planar


def _line(a, b) -> tuple:
    return ("line", [float(a[0]), float(a[1]), float(a[2]), float(b[0]), float(b[1]), float(b[2])])


def _arc_xz(r: float, cx: float, cz: float, a0: float, a1: float) -> tuple:
    """An arc in the XZ plane about (cx, 0, cz), from angle a0 to a1 (radians, measured from +X toward +Z)"""
    # centre, axis, reference direction, radius, start and end angles; the axis is -Y so that a positive
    # angle turns from +X toward +Z
    return ("arc", [cx, 0.0, cz, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, r, a0, a1])


def _closed_profile(pieces: list) -> list:
    """Drop zero-length lines from a closed profile"""
    out = []
    for p in pieces:
        if p[0] == "line":
            v = p[1]
            if math.dist(v[0:3], v[3:6]) < 1e-12:
                continue
        out.append(p)
    return out


def _revolve_z(profile: list, angle_deg: float) -> Any:
    """A closed XZ profile revolved about +Z by angle_deg (from the XZ plane toward +Y)"""
    return _call("revolve", kg.revolve, _closed_profile(profile), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
                 math.radians(angle_deg), angle_deg < 360)


def _one_axis(meridian_pieces: list, z0: float, z1: float, p_start, p_end) -> list:
    """OCCT's one-axis primitive profile: a meridian from p_start to p_end closed by lines to the axis"""
    prof = list(meridian_pieces)
    prof.append(_line(p_end, (0.0, 0.0, z1)))
    prof.append(_line((0.0, 0.0, z1), (0.0, 0.0, z0)))
    prof.append(_line((0.0, 0.0, z0), p_start))
    if abs(z1 - z0) < 1e-12:
        # both closing lines run along one radius: they leave the chord between the meridian's ends
        prof = list(meridian_pieces) + [_line(p_end, p_start)]
    return prof


def _nk() -> Any:
    return kb_.NK()


def _native(op: str, fn, *args) -> Any:
    """A step 6b-rest trait call: its result's shape (lineage kept for the body that wraps it); a refusal is
    the kernel's error"""
    try:
        return kg._keep(fn(_nk(), *args))
    except kb_.KernelError as e:
        raise kb_.refused(op, e) from None


def _face_at(face: Face) -> tuple[Any, int]:
    """(native shape of the face's body, the face's index in it)"""
    node = face.wrapped
    return node.body._shape, node.index


def _loft_body(objs: Iterable[Vertex | Wire], filled: bool, ruled: bool) -> Any:
    """upstream's _make_loft on the active kernel (trait loft_sections): a kernel body (a solid when filled)"""
    objs = list(objs)
    if len(objs) < 2:
        raise ValueError("More than one wire is required")
    is_v = [isinstance(o, Vertex) for o in objs]
    vertex_count = sum(is_v)
    if vertex_count > 2:
        raise ValueError("Only two vertices are allowed")
    if vertex_count == 1 and not (is_v[0] or is_v[-1]):
        raise ValueError("The vertex must be either at the beginning or end of the list")
    if vertex_count == 2:
        if len(objs) == 2:
            raise ValueError("You can't have only 2 vertices to loft; try adding some wires")
        if not (is_v[0] and is_v[-1]):
            raise ValueError("The vertices must be at the beginning and end of the list")
    curves = [o._curve() for o in objs if not isinstance(o, Vertex)]
    if filled and not all(c.closed for c in curves):
        raise ValueError("A loft into a solid needs closed wires")
    start = tuple(Vector(objs[0])) if is_v[0] else None
    end = tuple(Vector(objs[-1])) if is_v[-1] else None
    return _native("loft", _native_mod().loft_sections, [c.data() for c in curves], bool(ruled), bool(filled), start,
                   end)


def _native_mod() -> Any:
    from mechfaber_cad_kernel import _native as nat

    return nat


def _extrude_face(face: Face, d: Vector, draft: float = 0.0, inner_draft: float = 0.0) -> Any:
    """A kernel solid: a face extruded along d (trait extrude_face: a curved face with ruled walls; a planar one
    with its outer loop and holes drafted)"""
    shape, index = _face_at(face)
    return _native("extrude", _native_mod().extrude_face, shape, index, tuple(d.normalized()), d.length,
                   float(draft), float(inner_draft))


def _shell_body(shell: Shell) -> tuple[Any, bool]:
    """(ICadKernel shape, closed) of a shell's faces sewn together (None: no faces)"""
    leaves = _leaves(shell.wrapped)
    if len(leaves) == 1 and leaves[0].kind in ("shell", "solid"):
        s = leaves[0].body._shape
        return s, s.counts()["solids"] > 0
    sheets = []
    for leaf in leaves:
        if leaf.kind == "face":
            sheets.append(kb_.face_sheet(leaf)._shape)
        elif leaf.kind in ("shell", "solid"):
            sheets.append(leaf.body._shape)
    if not sheets:
        return None, False
    try:
        return kb_.NK().sew(sheets, TOLERANCE)  # build123d 0.14 sews at TOLERANCE
    except kb_.KernelError as e:
        raise kb_.refused("sew", e) from None


_FILLET_ADVICE = ", try a smaller value or use max_fillet() to find the largest valid fillet radius"


class FilletError(ValueError):
    """A fillet the kernel refused. Its message names the edges at fault, which takes a fillet of every selected
    chain on its own: that is worked out when the message is first read, so a caller that only catches the
    refusal (to try a smaller radius) does not wait for it."""

    def __init__(self, radius: float, details: Callable[[], str]):
        super().__init__()
        self._radius, self._details, self._message = radius, details, None

    def __str__(self) -> str:
        if self._message is None:
            try:
                details = self._details()
            except Exception:  # pylint: disable=broad-exception-caught
                details = ""  # diagnostics must not mask the kernel's failure
            self._message = f"Failed creating a fillet with radius of {self._radius}{details}{_FILLET_ADVICE}"
            self._details = None  # with it goes the body it held
        return self._message

    @property
    def args(self) -> tuple:  # type: ignore[override]
        """The message, as of any ValueError"""
        return (str(self),)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self)!r})"

    def __reduce__(self):
        # copied or sent to another process: the message, not the body behind it
        return _read_fillet_error, (str(self),), {"__notes__": list(getattr(self, "__notes__", ()))}


def _read_fillet_error(message: str) -> FilletError:
    error = FilletError(0.0, str)
    error._message, error._details = message, None
    return error


def _face_width(P: Any, pairs: list) -> list[float]:
    """How far each face reaches from one of its edges, for (face, edge) pairs (the kernel's face_widths)"""
    return kb_.NK_native().face_widths(kb_.NK(), P._shape, pairs)


def _fillet_probe(P: Any, chain: list[int], radius: float) -> str | None:
    """None when this tangent chain can take the radius alone; else the reason it cannot (the kernel is asked
    to fillet the chain alone; it reports no per-contour status, so a refusal reads as OCCT's "no starting
    solution")."""
    if any(w < radius - 1e-9 for w in _face_width(P, [(fi, i) for i in chain for fi in P._edges[i].faces])):
        return "no starting solution"  # a face narrower than the radius: the rolling ball has no start
    try:
        kb_.NK().fillet(P._shape, [int(i) for i in chain], float(radius))
        return None
    except kb_.KernelError:
        return "no starting solution"


def _fillet_failure_details(P: Any, selected: list[tuple[int, Any]], radius: float) -> str:
    """Describe the selected edges whose tangent chains the kernel cannot fillet on their own, in the
    format of upstream's diagnostics (the active kernel reports no per-contour status: a chain that does not
    fillet alone is reported as having no starting solution)."""
    faulty: dict[str, set[int]] = {}
    seen: dict[tuple, str | None] = {}
    for _, (i, _e) in enumerate(selected):
        if i is None:
            continue
        chain = tuple(sorted(kb_.tangent_chain(P, [i])[0]))
        if not chain:
            continue  # a smooth edge: no spine, nothing of it was filleted (as OCCT, no contour to report)
        if chain not in seen:
            seen[chain] = _fillet_probe(P, list(chain), radius)
        reason = seen[chain]
        if reason is not None:
            faulty.setdefault(reason, set()).update(chain)
    if not faulty:
        return ""
    sel_idx = {i for i, _ in selected if i is not None}
    rejected: set[int] = set()
    groups = []
    for reason, edges in faulty.items():
        entries = []
        for k, (i, e) in enumerate(selected):
            if i in edges:
                rejected.add(k)
                entries.append(f"[{k}] at {e.center():.6g}")
        tangent_count = len(edges - sel_idx)
        if tangent_count:
            noun = "edge" if tangent_count == 1 else "edges"
            entries.append(f"{tangent_count} additional tangent {noun}")
        groups.append(f"{reason}: {', '.join(entries)}")
    return f" on {len(rejected)} of {len(selected)} edges ({'; '.join(groups)})"


def _bbox_reach(shapes: Iterable[Shape]) -> float:
    bb = None
    for s in shapes:
        b = s.bounding_box()
        bb = b if bb is None else bb.add(b)
    return 0.0 if bb is None else bb.diagonal


# ----------------------------------------------------------------------------- Mixin3D


class Mixin3D(Shape):
    """Additional methods to add to 3D Shape classes"""

    find_intersection_points = Mixin2D.find_intersection_points

    # ---- Operators ----

    def __add__(self, other):
        """fuse shape to self operator +; joints among other are bound to the result"""
        joints, shapes = Mixin3D._joint_operands(other)
        result = super().__add__(shapes)
        return result._with_joints(joints) if joints else result

    @staticmethod
    def _joint_operands(other):
        """Separate the joints from the shapes in a ``+`` operand"""
        if isinstance(other, Joint):
            return [other], None
        if other is None or isinstance(other, Shape):
            return [], other
        items = list(other)
        return ([o for o in items if isinstance(o, Joint)], [o for o in items if not isinstance(o, Joint)])

    def _with_joints(self, joints):
        """A copy of self, sharing its geometry, with copies of ``joints`` bound to it"""
        joints = list(joints)
        labels = [joint.label for joint in joints]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Joint labels must be unique, got {labels}")
        result = copy.copy(self)
        for joint in joints:
            if not joint.label:
                raise ValueError("A joint added to a part needs a label")
            result.joints[joint.label] = copy.deepcopy(joint)
        return result

    @property
    def _dim(self) -> int | None:
        return 3

    @classmethod
    def extrude(cls, obj: Shape, direction: VectorLike):
        """Unused - only here because Mixin1D is a subclass of Shape"""
        return NotImplemented

    @staticmethod
    def _make_3d_result(shape: Any) -> Solid | Any:
        """Wrap a 3D operation result as topology, not as the source subclass."""
        if isinstance(shape, Shape):
            shape = shape.wrapped
        solids = _solid_leaves(shape)
        if len(solids) == 1:
            return Solid(solids[0])
        return _CLS["Part"]([Solid(n) for n in solids])

    def _single_body(self):
        solids = _solid_leaves(self.wrapped)
        if len(solids) != 1:
            raise kb_.unsupported(f"this operation on {len(solids)} solids at once")
        return solids[0].body

    def center(self, center_of: CenterOf = CenterOf.MASS) -> Vector:
        self._needs_geometry("center")
        if center_of == CenterOf.GEOMETRY:
            raise ValueError("Center of GEOMETRY is not supported for this object")
        return super().center(center_of)

    # ---- mass properties (the active kernel's volume integrals) ----

    def _mass_props(self) -> list:
        return [kb_._kbody.massprops(s.body) for s in _solid_leaves(self.wrapped)]

    def _inertia_about_origin(self) -> tuple[float, tuple[float, float, float], list[list[float]]]:
        """(volume, centroid, inertia tensor about the centroid) of all solids together"""
        props = self._mass_props()
        vol = sum(p.volume for p in props)
        if not props or abs(vol) < 1e-300:
            return 0.0, (0.0, 0.0, 0.0), [[0.0] * 3 for _ in range(3)]
        c = tuple(sum(p.volume * p.centroid[i] for p in props) / vol for i in range(3))
        out = [[0.0] * 3 for _ in range(3)]
        for p in props:
            d = [p.centroid[i] - c[i] for i in range(3)]
            dd = sum(x * x for x in d)
            for i in range(3):
                for j in range(3):
                    # parallel axis theorem, moving each solid's tensor to the common centroid
                    out[i][j] += p.inertia[i][j] + p.volume * ((dd if i == j else 0.0) - d[i] * d[j])
        return vol, c, out

    @property
    def matrix_of_inertia(self) -> list[list[float]]:
        """The inertia tensor about the centre of mass (density 1), as OCCT's GProp gives it"""
        if self.is_empty:
            return [[0.0, 0.0, 0.0] for _ in range(3)]
        return self._inertia_about_origin()[2]

    @property
    def static_moments(self) -> tuple[float, float, float]:
        """The first moments of volume about the YZ, XZ and XY planes"""
        if self.is_empty:
            return (0.0, 0.0, 0.0)
        vol, c, _ = self._inertia_about_origin()
        return (vol * c[0], vol * c[1], vol * c[2])

    @property
    def principal_properties(self) -> list[tuple[Vector, float]]:
        """The principal moments of inertia and their axes"""
        self._needs_geometry("principal axes")
        import numpy as np

        _, _, m = self._inertia_about_origin()
        w, v = np.linalg.eigh(np.array(m, dtype=float))
        out = []
        for k in range(3):
            out.append((Vector(*[float(x) for x in v[:, k]]), float(w[k])))
        # OCCT orders the principal moments as computed for its frame; keep repeated moments by axis order
        if abs(out[0][1] - out[1][1]) < 1e-9 * max(1.0, abs(out[0][1])) and abs(out[1][1] - out[2][1]) < 1e-9 * max(
            1.0, abs(out[1][1])
        ):
            out = [(Vector(1, 0, 0), out[0][1]), (Vector(0, 1, 0), out[1][1]), (Vector(0, 0, 1), out[2][1])]
        else:
            # the unique moment along an axis keeps that axis' place (a cylinder: Ixx, Iyy, then Izz)
            def axis_rank(item):
                vec = item[0]
                comps = [abs(vec.X), abs(vec.Y), abs(vec.Z)]
                return comps.index(max(comps))

            ranks = [axis_rank(o) for o in out]
            if sorted(ranks) == [0, 1, 2]:
                out = [o for _, o in sorted(zip(ranks, out), key=lambda t: t[0])]
        return out

    def radius_of_gyration(self, axis: Axis) -> float:
        """The radius of gyration about an axis"""
        self._needs_geometry("radius of gyration")
        vol, c, m = self._inertia_about_origin()
        if vol <= 0:
            return 0.0
        d = axis.direction.normalized()
        dv = (d.X, d.Y, d.Z)
        i_c = sum(dv[i] * m[i][j] * dv[j] for i in range(3) for j in range(3))
        r = Vector(c) - axis.position
        dist2 = r.length**2 - r.dot(d) ** 2
        return math.sqrt(max(0.0, (i_c + vol * dist2) / vol))

    @property
    def orientation(self) -> Vector:
        self._needs_geometry("orientation")
        return self.location.orientation

    @orientation.setter
    def orientation(self, rotations: VectorLike):
        loc = self.location
        loc.orientation = Vector(rotations)
        self.locate(loc)

    @property
    def position(self) -> Vector:
        self._needs_geometry("position")
        return self.location.position

    @position.setter
    def position(self, value: VectorLike):
        loc = self.location
        loc.position = Vector(value)
        self.locate(loc)

    # ---- blends ----

    def _selected_indices(self, P: Any, edges: list[Edge]) -> list[tuple[int | None, Edge]]:
        """(body edge index or None, edge) for each selected edge, in the caller's order"""
        out = []
        for e in edges:
            idx = None
            for n in e._edge_nodes():
                i = kb_.edge_index_in(P, n)
                if i is not None and not P._edges[i].seam:
                    idx = i
                    break
            out.append((idx, e))
        return out

    def fillet(self, radius: float, edge_list: Iterable[Edge]) -> Solid | Any:
        """Fillet the given edges of this solid

        Raises:
            ValueError: The fillet could not be created.
        """
        edges = list(edge_list)
        solids = _solid_leaves(self.wrapped)
        if not solids:
            raise ValueError("fillet / chamfer needs a solid")
        out = []
        for s in solids:
            P = s.body
            selected = self._selected_indices(P, edges)
            idx = []
            for i, _ in selected:
                if i is not None and i not in idx:
                    idx.append(i)
            if not idx:
                out.append(s)
                continue
            try:
                out.append(SolidNode(kb_.fillet(P, idx, radius)))
            except kb_.BackendError as err:
                # the edges as they are now: the caller may move its own before the message is read
                then = [(i, e.wrapped) for i, e in selected]
                failure = FilletError(
                    radius, lambda: _fillet_failure_details(P, [(i, Edge(w)) for i, w in then], radius))
                # the message is upstream's, word for word (its tests compare it); the kernel's own reason goes with it
                failure.add_note(f"The kernel's reason: {err}")
                raise failure from err
        return self._blend_result(out)

    def _blend_result(self, out: list[SolidNode]):
        if len(out) == 1:
            new = Solid(out[0])
        else:
            new = _CLS["Part"]([Solid(n) for n in out])
        self.copy_attributes_to(new, ["wrapped", "_NodeMixin__children"])
        # the record of the blend (its kernel lineage is on the result's bodies): this shape was there
        return new._made_by(ShapeHistory([self.wrapped], []))

    def chamfer(self, length: float, length2: float | None, edge_list: Iterable[Edge],
                face: Face | None = None) -> Solid | Any:
        """Chamfer the given edges of this solid (length2 for an unequal chamfer, measured on face)"""
        edges = list(edge_list)
        if face:
            face_edges = face.edges()
            for e in edges:
                if not any(e.is_same(fe) or e.geom_equal(fe) for fe in face_edges):
                    raise ValueError("Some edges are not part of the face")
        solids = _solid_leaves(self.wrapped)
        if not solids:
            raise ValueError("fillet / chamfer needs a solid")
        out = []
        try:
            for s in solids:
                P = s.body
                idx = []
                for i, _ in self._selected_indices(P, edges):
                    if i is not None and i not in idx:
                        idx.append(i)
                if not idx:
                    out.append(s)
                    continue
                firsts = None
                if face is not None and length2 is not None:
                    fi = kb_.face_index_in(P, face.wrapped)
                    if fi is None:
                        raise ValueError("Some edges are not part of the face")
                    firsts = [fi] * len(idx)
                out.append(SolidNode(kb_.chamfer(P, idx, length, length2 or None, firsts)))
        except kb_.BackendError as err:
            raise ValueError(f"Failed creating a chamfer, try a smaller length value(s): {err}") from err
        new_shape = self._blend_result(out)
        if not new_shape.is_valid:
            failure = ValueError("Failed creating a chamfer, try a smaller length value(s)")  # upstream's text
            failure.add_note("The kernel built the chamfer, but the result is not a valid solid")
            raise failure
        return new_shape

    def max_fillet(self, edge_list: Iterable[Edge], tolerance=0.1, max_iterations: int = 10) -> float:
        """Find the largest fillet radius for the given edges with a binary search

        Raises:
            RuntimeError: failed to find the max value
            ValueError: the provided Shape is invalid
        """
        if not self.is_valid:
            raise ValueError("Invalid Shape")
        edges = list(edge_list)
        P = self._single_body()
        idx = [i for i, _ in self._selected_indices(P, edges) if i is not None]
        idx = list(dict.fromkeys(idx))
        chain = kb_.tangent_chain(P, idx)[0] if idx else []

        def works(r: float) -> bool:
            if r <= 0:
                return True
            try:
                kb_.NK().fillet(P._shape, [int(i) for i in chain], float(r))
                return True
            except kb_.KernelError:
                return False

        def search(lo: float, hi: float, it: int) -> float:
            mid = (lo + hi) / 2
            if it == max_iterations:
                raise RuntimeError(f"Failed to find the max value within {tolerance} in {max_iterations}")
            if not works(mid):
                return search(lo, mid, it + 1)
            if mid - lo <= tolerance:
                return mid
            return search(mid, hi, it + 1)

        return search(0.0, 2 * self.bounding_box().diagonal, 0)

    # ---- clean ----

    def clean(self):
        """Merge the faces that lie on one plane and meet (Shape.clean: topology/_clean.py)"""
        return Shape.clean(self)

    def split(self, tool, keep=None):
        """Split by planes, faces or shells (Shape.split: topology/_split.py)"""
        from build123d.build_enums import Keep

        return Shape.split(self, tool, Keep.TOP if keep is None else keep)

    def drawing_view(self, viewpoint: VectorLike, up: VectorLike = (0, 0, 1), look_at: VectorLike | None = None,
                     focus: float | None = None):
        """The line drawing of this shape as seen from a viewpoint (Mixin1D.drawing_view)"""
        return Mixin1D.drawing_view(self, viewpoint, up, look_at, focus)

    @deprecated("project_to_viewport is deprecated; use drawing_view instead.")
    def project_to_viewport(self, viewport_origin: VectorLike, viewport_up: VectorLike = (0, 0, 1),
                            look_at: VectorLike | None = None, focus: float | None = None):
        """project_to_viewport (deprecated: use drawing_view)"""
        return self.drawing_view(viewport_origin, viewport_up, look_at, focus)

    # ---- queries ----

    def is_inside(self, point: VectorLike, tolerance: float = 1.0e-6) -> bool:
        p = tuple(Vector(point))
        for s in _solid_leaves(self.wrapped):
            r = kb_._kbody.classify(s.body, p)
            if r in ("inside", "boundary"):
                return True
        return False

    # ---- offsets ----

    def offset_3d(self, openings: Iterable[Face] | None, thickness: float, tolerance: float = 0.0001,
                  kind: Kind = Kind.ARC) -> Solid:
        """An offset solid of self; with openings, a shell open at those faces (positive thickness grows
        outward, negative inward)

        Raises:
            ValueError: Kind.TANGENT not supported
            RuntimeError: the kernel could not build the offset
        """
        return self._thick(openings, thickness, kind, "offset", closed_void=False)

    def hollow(self, faces: Iterable[Face] | None, thickness: float, tolerance: float = 0.0001,
               kind: Kind = Kind.ARC) -> Solid:
        """The shelled solid of self (positive thickness shells outward, negative inward); with no faces, a
        closed solid with an inner void"""
        return self._thick(faces, thickness, kind, "hollow", closed_void=True)

    def _thick(self, openings, thickness: float, kind: Kind, what: str, closed_void: bool) -> Solid:
        openings = list(openings) if openings else []
        if kind == Kind.TANGENT:
            raise ValueError("Kind.TANGENT not supported")
        P = self._single_body()
        join = "arc" if kind != Kind.INTERSECTION else "intersection"
        opens = []
        for f in openings:
            i = kb_.face_index_in(P, f.wrapped)
            if i is None:
                raise ValueError("an opening is not a face of this solid")
            opens.append(i)
        t = float(thickness)
        nat = _native_mod()
        try:
            if opens and t > 0:
                res = nat.shell_outward(_nk(), P._shape, opens, t, join)
            elif opens or (closed_void and t < 0):
                # the trait's shell: a negative thickness grows inward
                res = nat.shell(_nk(), P._shape, opens, t, join)
            elif closed_void:
                grown = nat.offset_solid(_nk(), P._shape, t, join).shape
                res = _nk().boolean("cut", grown, [P._shape])
            else:
                res = nat.offset_solid(_nk(), P._shape, t, join)
        except kb_.KernelError as err:
            raise RuntimeError(f"{what} Error, an alternative kind may resolve this error") from err
        result = _bodies_result([kg._keep(res)])
        self.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result

    def dprism(self, basis: Face | None, bounds: list[Face | Wire], depth: float | None = None,
               taper: float = 0, up_to_face: Face | None = None, thru_all: bool = True,
               additive: bool = True) -> Solid:
        """Make a prismatic feature (additive or subtractive) from profiles on the solid"""
        from .two_d import sort_wires_by_build_order

        if isinstance(bounds[0], Wire):
            faces = [Face(p[0], p[1:]) for p in sort_wires_by_build_order(bounds)]
        else:
            faces = list(bounds)
        shape: Shape = self
        reach = _bbox_reach([self, *faces]) * 2 + 1.0
        for face in faces:
            n = face.normal_at()
            if up_to_face is not None:
                limit = Plane(up_to_face)
                denom = n.dot(limit.z_dir)
                dist = (limit.origin - face.center()).dot(limit.z_dir) / denom if abs(denom) > 1e-12 else reach
                if dist < 0:
                    n, dist = -n, -dist
                tool = Solid.extrude_taper(face, n * dist, taper) if taper else Solid.extrude(face, n * dist)
            elif thru_all or depth is None:
                # through all: the profile's prism both ways through the whole solid
                back = face.moved(Location(tuple(n * -reach)))
                tool = Solid.extrude(back, n * (2 * reach))
            else:
                tool = Solid.extrude_taper(face, n * depth, taper) if taper else Solid.extrude(face, n * depth)
            shape = shape.fuse(tool) if additive else shape.cut(tool)
        result = self.__class__(shape.wrapped) if not isinstance(shape, ShapeList) else shape
        self.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result


# ----------------------------------------------------------------------------- Solid


class Solid(Mixin3D):
    """A closed volume"""

    order = 3.0
    build123d_type = "Solid"

    def __init__(self, obj: Any = None, label: str = "", color: Color | None = None, material=None,
                 joints: dict | None = None, parent=None):
        if isinstance(obj, Shell):
            obj = Solid._make_solid(obj)
        if isinstance(obj, Shape):
            obj = obj.wrapped
        if obj is not None and not isinstance(obj, Node):
            raise TypeError(f"Solid can't be made from a {type(obj).__name__}")
        if isinstance(obj, CompoundNode):
            leaves = _leaves(obj)
            if len(leaves) == 1 and leaves[0].kind == "solid":
                obj = leaves[0]
        super().__init__(obj, label, color, None)
        if material is not None:
            self.material = material
        from .shape_core import JointDict

        self._joints = JointDict(self, joints or {})
        self.parent = parent

    @classmethod
    def _make_solid(cls, shell: Shell) -> Node:
        """A solid node from a closed shell"""
        if not shell:
            return None
        body, closed = _shell_body(shell)
        if body is None or not closed:
            raise ValueError(
                "the shell is not closed, so it does not enclose a solid: check shell.is_manifold"
            )
        return SolidNode(kb_.Part(body))

    @property
    def joints(self):
        return self._joints

    @joints.setter
    def joints(self, value):
        from .shape_core import JointDict

        self._joints = JointDict(self, value or {})

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        """mass - the mass of this Solid"""
        return self.compute_mass(mass_unit, length_unit)

    @property
    def geom_type(self) -> Any:
        if self.is_empty:
            raise ValueError("Cannot determine geometry type of an empty shape")
        return GeomType.OTHER

    def solids(self, select=None) -> ShapeList[Solid]:
        return ShapeList([self]) if not self.is_empty else ShapeList()

    def solid(self) -> Solid:
        return self

    # ---- primitives ----

    @classmethod
    def from_bounding_box(cls, bbox: BoundBox | OrientedBoundBox) -> Solid:
        """A box of the same dimensions and location"""
        if isinstance(bbox, BoundBox):
            return Solid.make_box(*bbox.size).locate(Location(bbox.min))
        moved_plane: Plane = Plane(Location(-bbox.size / 2)).moved(bbox.location)
        return Solid.make_box(bbox.size.X, bbox.size.Y, bbox.size.Z, plane=moved_plane)

    @classmethod
    def make_box(cls, length: float, width: float, height: float, plane: Plane = Plane.XY) -> Solid:
        body = _call("box", kb_.NK().box, (float(length), float(width), float(height)))
        return cls(_place(body, plane))

    @classmethod
    def make_cylinder(cls, radius: float, height: float, plane: Plane = Plane.XY, angle: float = 360) -> Solid:
        if angle >= 360:
            body = _call("cylinder", kb_.NK().cylinder, float(radius), float(height))
        else:
            prof = [_line((0, 0, 0), (radius, 0, 0)), _line((radius, 0, 0), (radius, 0, height)),
                    _line((radius, 0, height), (0, 0, height)), _line((0, 0, height), (0, 0, 0))]
            body = _revolve_z(prof, angle)
        return cls(_place(body, plane))

    @classmethod
    def make_cone(cls, base_radius: float, top_radius: float, height: float, plane: Plane = Plane.XY,
                  angle: float = 360) -> Solid:
        if angle >= 360:
            r1, r2, h = float(base_radius), float(top_radius), float(height)
            if r1 == 0:
                # the kernel wants the base radius > 0: built apex-up, turned over (X 180) and lifted by h
                body = _call("cone", kb_.NK().cone, r2, r1, h).moved(
                    [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, h], [0, 0, 0, 1]])
            else:
                body = _call("cone", kb_.NK().cone, r1, r2, h)
        else:
            r1, r2, h = float(base_radius), float(top_radius), float(height)
            prof = [_line((0, 0, 0), (r1, 0, 0)), _line((r1, 0, 0), (r2, 0, h)), _line((r2, 0, h), (0, 0, h)),
                    _line((0, 0, h), (0, 0, 0))]
            body = _revolve_z(prof, angle)
        return cls(_place(body, plane))

    @classmethod
    def make_sphere(cls, radius: float, plane: Plane = Plane.XY, angle1: float = -90, angle2: float = 90,
                    angle3: float = 360) -> Solid:
        r = float(radius)
        if angle1 <= -90 and angle2 >= 90 and angle3 >= 360:
            body = _call("sphere", kb_.NK().sphere, r)
        else:
            a1, a2 = math.radians(max(-90.0, angle1)), math.radians(min(90.0, angle2))
            p1 = (r * math.cos(a1), 0.0, r * math.sin(a1))
            p2 = (r * math.cos(a2), 0.0, r * math.sin(a2))
            prof = _one_axis([_arc_xz(r, 0.0, 0.0, a1, a2)], p1[2], p2[2], p1, p2)
            body = _revolve_z(prof, min(360.0, angle3))
        return cls(_place(body, plane))

    @classmethod
    def make_torus(cls, major_radius: float, minor_radius: float, plane: Plane = Plane.XY, start_angle: float = 0,
                   end_angle: float = 360, major_angle: float = 360) -> Solid:
        R, r = float(major_radius), float(minor_radius)
        if major_angle >= 360 and (end_angle - start_angle) >= 360:
            body = _call("torus", kb_.NK().torus, R, r)
        else:
            sweep = end_angle - start_angle
            if sweep >= 360:
                prof = [_arc_xz(r, R, 0.0, 0.0, 2 * math.pi)]
            else:
                a1, a2 = math.radians(start_angle), math.radians(end_angle)
                p1 = (R + r * math.cos(a1), 0.0, r * math.sin(a1))
                p2 = (R + r * math.cos(a2), 0.0, r * math.sin(a2))
                prof = _one_axis([_arc_xz(r, R, 0.0, a1, a2)], p1[2], p2[2], p1, p2)
            body = _revolve_z(prof, min(360.0, major_angle))
        return cls(_place(body, plane))

    @classmethod
    def make_wedge(cls, delta_x: float, delta_y: float, delta_z: float, min_x: float, min_z: float, max_x: float,
                   max_z: float, plane: Plane = Plane.XY) -> Solid:
        """OCCT's wedge: base x in [0, dx], z in [0, dz] at y = 0; top x in [min_x, max_x], z in [min_z, max_z]
        at y = dy"""
        body = _call("wedge", _nk().wedge, float(delta_x), float(delta_y), float(delta_z), float(min_x),
                     float(min_z), float(max_x), float(max_z))
        return cls(_place(body, plane))

    # ---- from profiles ----

    @classmethod
    def extrude(cls, obj: Shape, direction: VectorLike) -> Solid:
        """Extrude a Face into a Solid

        Raises:
            ValueError: Unsupported class
        """
        d = Vector(direction)
        if not isinstance(obj, Face):
            raise ValueError(f"extrude of a {type(obj).__name__} into a solid is not supported; extrude a Face")
        return cls(SolidNode(kb_.Part(_extrude_face(obj, d))))

    @classmethod
    def extrude_linear_with_rotation(cls, section: Face | Wire, center: VectorLike, normal: VectorLike,
                                     angle: float, inner_wires: list[Wire] | None = None) -> Solid:
        """A twisted prism: the section extruded along normal while turning angle degrees about the axis
        through center (the trait's law sweep)"""
        center, normal = Vector(center), Vector(normal)
        if isinstance(section, Face) and _degenerate_outer(section):
            _check_sweep_profile(section)
        outer, inners = _profile_wires(section, inner_wires)
        for w in [outer] + inners:
            _check_sweep_profile(w)
        path = [_line(tuple(center), tuple(center + normal))]
        nat = _native_mod()

        def twisted(w: Wire) -> Any:
            return _native("extrude_linear_with_rotation", nat.sweep_laws, w._curve().data(),
                           tuple(normal.normalized()), path, math.radians(angle))

        body = twisted(outer)
        holes = [twisted(w) for w in inners]
        if holes:
            body = _call("extrude_linear_with_rotation", _nk().boolean, "cut", body, holes).shape
        return _bodies_result([body])

    @classmethod
    def extrude_taper(cls, profile: Face, direction: VectorLike, taper: float, flip_inner: bool = True) -> Solid:
        """Extrude a profile with its sides leaning taper degrees (positive narrows away from the profile);
        with flip_inner the holes lean the other way, as a draft does

        Raises:
            RuntimeError: the taper collapses the profile over the extrusion distance
        """
        d = Vector(direction)
        t = math.radians(float(taper))
        try:
            body = _extrude_face(profile, d, t, -t if flip_inner else t)
        except kb_.BackendError as err:
            raise RuntimeError(
                f"Tapered extrusion of {taper} degrees over {d.length} could not be built. The taper may "
                "collapse the profile - reduce the taper or the extrusion distance"
            ) from err
        return _bodies_result([body])

    @classmethod
    def extrude_until(cls, profile: Face, target, direction: VectorLike, until: Until = Until.NEXT,
                      taper: float = 0.0) -> Solid | Any:
        """Extrude profile along direction until it meets the target (Until.NEXT / LAST forward,
        PREVIOUS / FIRST backward)

        Raises:
            ValueError: the profile does not reach the target, or only touches it
            RuntimeError: the tapered extrusion could not be built
        """
        direction = Vector(direction)
        if until in (Until.PREVIOUS, Until.FIRST):
            direction = direction * -1
            until = Until.NEXT if until == Until.PREVIOUS else Until.LAST
        stop = "next" if until == Until.NEXT else "last"
        targets = [kg.shape_of(s.body) for s in _solid_leaves(target.wrapped)]
        if not targets:
            raise ValueError("No intersection: extrusion does not contact target")
        shape, index = _face_at(profile)
        try:
            res = _native_mod().extrude_until(_nk(), shape, index, tuple(direction.normalized()), targets, stop,
                                              math.radians(float(taper)))
        except kb_.KernelError as e:
            if e.kernel_code == "TaperCloses":
                raise RuntimeError(e.message) from None
            if e.code == "Empty":
                raise ValueError(f"No intersection: extrusion does not contact target ({e.message})") from None
            raise ValueError(
                "the surface reached does not cut the extrusion - the profile lies in it, or only touches it "
                f"({e.message})"
            ) from None
        return _bodies_result([kg._keep(res)])

    @classmethod
    def revolve(cls, section: Face | Wire, angle: float, axis: Axis, inner_wires: list[Wire] | None = None) -> Solid:
        loops = _section_loops(section)
        if isinstance(section, Wire):
            for w in inner_wires or []:
                loops.append(w._curve().data())
        data = [p for lp in loops for p in lp]
        direction = Vector(axis.direction)
        if abs(angle) >= 360:
            angle = 360.0
        elif angle < 0:
            # a turn the other way: the same turn about the reversed axis
            direction, angle = -direction, -angle
        body = _call("revolve", kg.revolve, data, tuple(axis.position), tuple(direction),
                     math.radians(angle), angle < 360)
        return cls(SolidNode(kb_.Part(body)))

    @classmethod
    def sweep(cls, section: Face | Wire, path: Wire | Edge, inner_wires: list[Wire] | None = None,
              make_solid: bool = True, is_frenet: bool = False, mode=None,
              transition: Transition = Transition.TRANSFORMED) -> Solid:
        """Sweep a cross section along a path

        Raises:
            ValueError: the section has a degenerate edge
        """
        if isinstance(section, Face) and _degenerate_outer(section):
            _check_sweep_profile(section)
        outer, inners = _profile_wires(section, inner_wires)
        for w in [outer] + inners:
            _check_sweep_profile(w)
        if mode is None:
            # the profile stays where it is on the path (OCCT's section placement)
            from .two_d import _sweep_placement  # pylint: disable=import-outside-toplevel

            place = _sweep_placement([outer] + inners, Wire(path.edges()))
            if place is not None:
                outer, inners = place * outer, [place * w for w in inners]
        path_c = path._curve()
        frame = "frenet" if is_frenet else "fixed"
        nat = _native_mod()

        def one(w: Wire) -> Any:
            c = w._curve()
            if isinstance(mode, Vector):
                # OCCT's fixed trihedron: the profile, turned square to the vector, is translated along the path
                return _native("sweep", nat.sweep_sections, [c.data()], path_c.data(), make_solid,
                               tuple(mode.normalized()), None)
            if isinstance(mode, (Wire, Edge)):
                # an auxiliary spine: the profile keeps facing it
                return _native("sweep", nat.sweep_sections, [c.data()], path_c.data(), make_solid, None,
                               mode._curve().data())
            return _call("sweep", kg.sweep, c.data(), path_c.data(), frame, None, make_solid,
                         transition.name.lower())

        body = one(outer)
        holes = [one(w) for w in inners]
        if holes:
            body = _call("sweep", _nk().boolean, "cut", body, holes).shape
        if not make_solid:
            return Shell(ShellNode(kb_.Sheet(body)))
        result = _bodies_result([body])
        if (result.solids()[0].wrapped.body._shape if result.solids() else kg.shape_of(body)).check() is not None:
            warnings.warn(
                "sweep created an invalid solid. A path with a sharp corner needs "
                "transition=Transition.RIGHT or Transition.ROUND, or a filleted "
                "path, and the section must be small enough to turn each corner.",
                stacklevel=2,
            )
        return result

    @classmethod
    def sweep_multi(cls, profiles: Iterable[Wire | Face], path: Wire | Edge, make_solid: bool = True,
                    is_frenet: bool = False, binormal=None) -> Solid:
        """Sweep through a sequence of profiles following a path (a loft of the profiles guided by the
        path)"""
        wires = []
        for p in profiles:
            if isinstance(p, Face) and _degenerate_outer(p):
                _check_sweep_profile(p)
            w = p if isinstance(p, Wire) else p.outer_wire()
            _check_sweep_profile(w)
            wires.append(w)
        if len(wires) < 2:
            raise ValueError("sweep_multi needs at least two profiles")
        b_vec = tuple(Vector(binormal).normalized()) if isinstance(binormal, Vector) else None
        aux = binormal._curve().data() if isinstance(binormal, (Wire, Edge)) else None
        body = _native("sweep_multi", _native_mod().sweep_sections, [w._curve().data() for w in wires],
                       path._curve().data(), make_solid, b_vec, aux)
        if not make_solid:
            return Shell(ShellNode(kb_.Sheet(body)))
        swept = _bodies_result([body])
        if kg.shape_of(body).check() is not None:
            warnings.warn(
                "sweep_multi created an invalid solid. The profiles may be too "
                "large for the curvature of the path or cross each other along it.",
                stacklevel=2,
            )
        return swept

    @classmethod
    def loft(cls, objs: Iterable[Vertex | Wire], ruled: bool = False) -> Solid:
        """Loft through wires, optionally starting or ending at a vertex

        Raises:
            ValueError: Too few wires
        """
        body = _loft_body(objs, True, ruled)
        return cls(SolidNode(kb_.Part(body)))

    @classmethod
    @deprecated("Solid.make_loft is deprecated; use Solid.loft instead.")
    def make_loft(cls, objs: Iterable[Vertex | Wire], ruled: bool = False) -> Solid:
        """make loft (deprecated: use loft)"""
        return cls.loft(objs, ruled)

    @classmethod
    def thicken(cls, surface: Face | Shell, depth: float, normal_override: VectorLike | None = None) -> Solid:
        """Thicken a face or shell along its normals into a solid

        Raises:
            RuntimeError: the kernel could not thicken the surface
        """
        adjusted = float(depth)
        if isinstance(surface, Face) and normal_override is not None:
            nrm = surface.normal_at(surface.center()).normalized()
            if nrm.dot(Vector(normal_override).normalized()) < 0:
                adjusted = -adjusted
        leaves = _leaves(surface.wrapped)
        if len(leaves) == 1 and leaves[0].kind == "face":
            sheet = kg.shape_of(kb_.face_sheet(leaves[0]))
        else:
            sheet, _closed = _shell_body(surface if isinstance(surface, Shell) else Shell(surface.faces()))
        if sheet is None:
            raise RuntimeError("Error applying thicken to given surface")
        # the faces' normals as build123d shows them (a face may carry a flip the sewn sheet does not):
        # the depth follows the first face's normal
        shape = kg.shape_of(sheet)
        f0 = surface.faces()[0]
        p0 = f0.center()
        S = kb_.Sheet(shape)
        near = min(kb_.body_faces(S), key=lambda f: (Vector(kb_.face_props(f)[1]) - p0).length)
        if Vector(kb_.surface_normal(near, tuple(p0))).dot(f0.normal_at(p0)) < 0:
            adjusted = -adjusted
        try:
            body = kg._keep(_native_mod().thicken_sheet(_nk(), sheet, adjusted, False))
        except kb_.KernelError as err:
            raise RuntimeError("Error applying thicken to given surface") from err
        return _bodies_result([body])

    def draft(self, faces: Iterable[Face], neutral_plane: Plane, angle: float) -> Solid:
        """Apply a draft angle to the given faces of the solid

        Raises:
            ValueError: a face is not a plane, cylinder or cone
            DraftAngleError: the draft could not be built
        """
        faces = list(faces)
        valid = {GeomType.PLANE, GeomType.CYLINDER, GeomType.CONE}
        for face in faces:
            if face.geom_type not in valid:
                raise ValueError(
                    f"Face {face} has unsupported geometry type {face.geom_type.name}. "
                    "Only PLANAR, CYLINDRICAL, and CONICAL faces are supported."
                )
        P = self._single_body()
        idx = []
        for face in faces:
            i = kb_.face_index_in(P, face.wrapped)
            # a face not of this solid, or a plane square to the pull direction, takes no draft
            square = face.geom_type == GeomType.PLANE and abs(face.normal_at().dot(neutral_plane.z_dir)) > 1 - 1e-9
            if i is None or square:
                raise DraftAngleError("Draft could not be added to a face.", face=face, problematic_shape=face)
            idx.append(i)
        n = neutral_plane.z_dir
        try:
            body = kg._keep(_native_mod().draft(_nk(), P._shape, idx, tuple(neutral_plane.origin), tuple(n), tuple(n),
                                                math.radians(angle)))
        except kb_.KernelError as err:
            raise DraftAngleError("Draft build failed on the given solid.", face=None, problematic_shape=self) from err
        result = Solid(SolidNode(kb_.Part(body)))
        self.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result


_CLS["Solid"] = Solid


def __getattr__(name: str):
    """Upstream helpers the faber backend has not ported: importable, refused when used"""
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _bridge

    return _bridge.missing(f"{__name__}.{name}")

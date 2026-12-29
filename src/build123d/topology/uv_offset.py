"""
build123d topology

name: uv_offset.py
by:   Gumyr (upstream); faber backend rewrite of the kernel-facing parts

desc:

    Grow or shrink a face within its own surface (Face.offset_2d).

    A planar face is offset in its plane. A cylindrical or conical face is laid
    out flat (a cylinder unrolls isometrically, a cone into a sector about its
    apex), offset there and written back through a UVFrame.

    On the faber backend the planar offset is done as a Minkowski sum or
    difference with the face's boundary: every boundary edge swept by a disc of
    the offset radius (a stadium round a line, an annular sector round an arc)
    is fused onto the face to grow it or cut from it to shrink it, by the exact
    coplanar booleans. That parts a face, closes holes and makes a face vanish
    the way an offset does. The swept regions, the cylinder's and cone's
    unrolling and its inverse are the kernel's (ICadKernel's flat_offset_bands,
    develop_edges, write_flat_edges). Mitred corners (Kind.INTERSECTION / TANGENT) take the
    offset of each boundary loop instead. Faces on other surfaces are offset
    along geodesics upstream; that is not available on this backend.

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
from typing import TYPE_CHECKING

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError

from build123d._knodes import FaceNode
from build123d.build_enums import Kind
from build123d.geometry import TOLERANCE, Plane

from . import _bridge as kb_
from . import uv_write as uw
from .one_d import Edge, Wire
from .shape_core import ShapeList
from .uv_write import UVFrame

if TYPE_CHECKING:  # pragma: no cover
    from .two_d import Face


def _face_cls():
    from .two_d import Face

    return Face


def offset_face_2d(face: Face, amount: float, kind: Kind = Kind.ARC, tolerance: float = 1e-4) -> ShapeList[Face]:
    """The face grown (amount > 0) or shrunk (amount < 0) within its own surface; every face of the result"""
    if face.is_empty:
        raise ValueError("Can't offset an empty face")
    if amount == 0:
        return ShapeList([face])
    S = face._surf()
    if face.is_planar is not None:
        return ShapeList(_offset_planar(face, amount, kind))
    if S.kind in ("cylinder", "cone"):
        return ShapeList(_offset_developable(face, amount, kind, tolerance))
    faces = _offset_geodesic(face, amount, kind, tolerance)
    if not faces:
        raise ValueError("nothing is left of the face")
    return ShapeList(faces)


# ----------------------------------------------------------------------------- planar


def _offset_planar(face: Face, amount: float, kind: Kind) -> list[Face]:
    Face = _face_cls()
    n = face.normal_at()
    plane = Plane(origin=face.center(), z_dir=n)
    flat = plane.to_local_coords(face)
    out = _offset_flat(flat, amount, kind)
    res = []
    for f in out:
        g = plane.from_local_coords(f)
        if g.normal_at().dot(n) < 0:
            g = g._flipped()
        res.append(g)
    return res


def _offset_flat(flat: Face, amount: float, kind: Kind) -> list[Face]:
    """A face on Plane.XY offset in its plane"""
    Face = _face_cls()
    if kind != Kind.ARC:
        return _offset_mitred(flat, amount, kind)
    nodes = _bands(flat.edges(), abs(amount))
    if not nodes:
        return [flat]
    if amount > 0:
        got = _fuse_all([flat.wrapped, *nodes])
    else:
        sweep = _fuse_all(nodes)
        # nothing left is the 2D boolean's empty answer (an empty list), never a refusal
        got = kb_.faces_boolean("cut", [flat.wrapped], sweep)
    faces = [Face(g) for g in got if Face(g).area > TOLERANCE]
    if not faces:
        raise ValueError("nothing is left of the face after the offset")
    return faces


def _fuse_all(nodes: list) -> list:
    """The union of flat faces, joined pairwise level by level: each boolean joins two results, whose own faces
    never touch, so the kernel is never asked to unite touching faces of one operand first"""
    groups = [[n] for n in nodes]
    while len(groups) > 1:
        joined = [kb_.faces_boolean("fuse", groups[i], groups[i + 1]) for i in range(0, len(groups) - 1, 2)]
        if len(groups) % 2:
            joined.append(groups[-1])
        groups = joined
    return groups[0] if groups else []


def _bands(edges, d: float) -> list:
    """The regions a disc of radius d sweeps along edges in Plane.XY (the kernel's flat_offset_bands), as faces"""
    try:
        bands = _native.FlatFrame.offset_bands(kb_.NK(), uw.edge_pieces(edges), d)
        return [FaceNode(kb_.Sheet(kb_.NK().planar_face(pieces)), 0) for pieces in bands]
    except KernelError as e:
        raise uw.refusal(e) from None

def _offset_mitred(flat: Face, amount: float, kind: Kind) -> list[Face]:
    Face = _face_cls()
    try:
        outer = flat.outer_wire().offset_2d(amount, kind=Kind.INTERSECTION)
        inners = [w.offset_2d(-amount, kind=Kind.INTERSECTION) for w in flat.inner_wires()]
    except NotImplementedError as e:
        raise RuntimeError(f"the planar offset failed with corners that are not arcs: {e}") from None
    if not all(w.is_closed for w in [outer, *inners]):
        # a wire handed back in pieces is a failed offset, not a face (build123d 0.14's _kernel_try)
        raise RuntimeError(f"2D offset failed with distance {amount}: the offset of a loop came back in pieces")
    if amount > 0:
        # grown until it closes on itself, an outline with corners that are not arcs comes back as one wire,
        # as if solid: the gap inside it that rounded corners keep is lost
        rounded = _offset_flat(Face(flat.outer_wire()), amount, Kind.ARC)
        if any(face.inner_wires() for face in rounded):
            raise RuntimeError(f"2D offset with {kind} closes the outline on itself and loses the gap inside; "
                               "Kind.ARC keeps it")
    base = Face(outer)
    if not inners:
        return [base]
    got = kb_.faces_boolean("cut", [base.wrapped], [Face(w).wrapped for w in inners])
    if not got:
        raise ValueError("nothing is left of the face after the offset")
    return [Face(g) for g in got]


# ----------------------------------------------------------------------------- cylinders and cones


def _offset_developable(face: Face, amount: float, kind: Kind, tolerance: float) -> list[Face]:
    """Laid out flat, offset there and written back (the kernel's exact unrolling, both ways)

    A face that goes all the way round (it has a seam edge) is laid out with its neighbouring turns beside it,
    so that the sides where it meets itself are not offset as boundary, and one turn of the result is kept
    (build123d 0.14's _offset_round / _offset_round_cone). Round a cone the flat plane has one circle about
    the apex for the turns: where there is not the room for the turns the offset can reach, a face with
    rounded corners is offset along geodesics instead, as on any surface, and one with others refused.
    """
    kf = uw.frame_at(face, face.location_at(0.5, 0.5), tolerance)
    mapping = uw._from6(kf.matrix) if kf.kind == "affine" else uw._point_map(kf)
    frame = UVFrame(face, mapping, tolerance, _kf=kf)
    S = face._surf()
    u0, u1, v0, v1 = face._uv_bounds()
    um = 0.5 * (u0 + u1)
    apex = None
    nearest = None
    if S.kind == "cone":
        from build123d.geometry import Vector
        from .zero_d import Vertex

        v_apex = -S.r / math.sin(S.a)
        nearest = face.distance_to(Vertex(*S.value(um, v_apex)))
        if nearest <= tolerance:
            raise ValueError("a face that reaches the apex of its cone cannot be offset within it")
        apex = Vector(*_to_flat(kf, [(um, v_apex)])[0], 0)
    flat = _flattened(face, kf)
    if face.seams:
        turn = _turn(kf, um, 0.5 * (v0 + v1), apex)
        if apex is not None:
            # angles about the apex measured from the middle of the flat face
            turn.centre = (flat.center() - apex).normalized()
        if apex is None:
            pieces = _offset_round(flat, amount, kind, turn)
        else:
            room = _cone_room(turn, amount, nearest)
            if room is not None:
                if kind == Kind.ARC:
                    # a geodesic steps over the apex without noticing (build123d 0.14's _by_surface)
                    if amount >= nearest - tolerance:
                        raise ValueError("the offset reaches the apex of the cone")
                    return _offset_geodesic(face, amount, kind, tolerance)
                raise ValueError(room)
            pieces = _offset_round_cone(flat, amount, kind, turn, nearest)
    else:
        pieces = _offset_flat(flat, amount, kind)
    if apex is not None and any(p.distance_to(apex) <= tolerance for p in pieces):
        raise ValueError("the offset reaches the apex of the cone")
    out = []
    for p in pieces:
        out.extend(frame.write_face(p))
    return out


def _to_flat(kf, uvs) -> list:
    try:
        return kf.to_flat(uvs).tolist()
    except KernelError as e:
        raise uw.refusal(e) from None


class _Turn:
    """A turn of the surface on the flat plane: a translation (a cylinder) or a rotation about the apex (a
    cone), with the flat face's middle direction from the apex"""

    def __init__(self, shift=None, apex=None, angle=0.0, centre=None):
        self.shift, self.apex, self.angle, self.centre = shift, apex, angle, centre

    def moved(self, flat, k: int):
        from build123d.geometry import Axis, Location

        if k == 0:
            return flat
        if self.apex is None:
            return flat.moved(Location(self.shift * k))
        return flat.rotate(Axis(self.apex, (0, 0, 1)), math.degrees(k * self.angle))


def _turn(kf, u: float, v: float, apex) -> _Turn:
    """The turn of the frame's surface: where (u, v) and (u + 2 pi, v) land flat"""
    from build123d.geometry import Vector

    a, b, c = (Vector(*p, 0) for p in _to_flat(kf, [(u, v), (u + 2 * math.pi, v), (u + 0.01, v)]))
    if apex is None:
        return _Turn(shift=b - a)
    # the angle of the whole sector (a turn of a cone unrolls to under a full circle, possibly more
    # than half of one): its size from the angle unrolled by a step of u, its sense likewise
    da, dc = a - apex, c - apex
    step = math.atan2(da.cross(dc).Z, da.dot(dc))
    return _Turn(apex=apex, angle=step * 2 * math.pi / 0.01, centre=(a - apex).normalized())


def _offset_round(flat, amount: float, kind: Kind, turn: _Turn) -> list:
    """A flat face a turn wide, offset as the unrolling of a face going all the way round a cylinder: its turns
    joined into a strip, offset, one period kept"""
    length = turn.shift.length
    axis = turn.shift.normalized()
    reach = 1 + math.ceil(abs(amount) / length)
    sources = _joined([turn.moved(flat, k) for k in range(-reach, reach + 1)])
    regions = [part for source in sources for part in _offset_flat(source, amount, kind)]
    if not regions:
        return []
    box = flat.bounding_box()
    start = min(box.min.X * axis.X + box.min.Y * axis.Y, box.max.X * axis.X + box.max.Y * axis.Y,
                box.min.X * axis.X + box.max.Y * axis.Y, box.max.X * axis.X + box.min.Y * axis.Y)
    across = (-axis.Y, axis.X)
    lows = []
    for r in regions:
        rb = r.bounding_box()
        lows += [x * across[0] + y * across[1] for x in (rb.min.X, rb.max.X) for y in (rb.min.Y, rb.max.Y)]
    lo, hi = min(lows) - 1.0, max(lows) + 1.0

    def at(a, c):
        return (axis.X * a + across[0] * c, axis.Y * a + across[1] * c, 0)

    window = _region([at(start, lo), at(start + length, lo), at(start + length, hi), at(start, hi)])
    return [p for r in regions for p in _common(r, window)]


_SHORT_OF_A_CIRCLE = 1e-3
_NEIGHBOUR = 0.05


def _cone_room(turn: _Turn, amount: float, nearest: float):
    """None when a face going round a cone has the room about the apex for the turns its offset can reach,
    else why not"""
    ratio = 1.5 * abs(amount) / nearest
    if ratio >= 1:
        return "the offset reaches too near the apex of the cone"
    spare = (2 * math.pi - _SHORT_OF_A_CIRCLE - abs(turn.angle)) / 2
    beside = max(math.asin(ratio), min(_NEIGHBOUR, spare))
    if beside > spare:
        return "the cone is too nearly flat for a face that goes round it to be offset by this much"
    return None


def _wedge(turn: _Turn, low: float, high: float, radius: float):
    """The flat face between two angles about the apex (from the face's middle direction), reaching past
    ``radius``"""
    steps = max(1, math.ceil((high - low) / (math.pi / 6)))
    step = (high - low) / steps
    c = turn.centre
    side = (-c.Y, c.X)
    reach = radius / math.cos(step / 2)
    rim = []
    for i in range(steps + 1):
        a = low + i * step
        rim.append((turn.apex.X + (c.X * math.cos(a) + side[0] * math.sin(a)) * reach,
                    turn.apex.Y + (c.Y * math.cos(a) + side[1] * math.sin(a)) * reach, 0))
    return _region([(turn.apex.X, turn.apex.Y, 0), *rim])


def _reach(apex, flats) -> float:
    far = 0.0
    for f in flats:
        b = f.bounding_box()
        far = max(far, *(math.hypot(x - apex.X, y - apex.Y) for x in (b.min.X, b.max.X) for y in (b.min.Y, b.max.Y)))
    return far + 1.0


def _offset_round_cone(flat, amount: float, kind: Kind, turn: _Turn, nearest: float) -> list:
    """A flat face a turn of a cone wide, offset with enough of the turn either side laid out beside it that
    the cut ends of those neighbours are too far off to reach the turn kept; one turn kept"""
    ratio = 1.5 * abs(amount) / nearest
    sector = abs(turn.angle)
    spare = (2 * math.pi - _SHORT_OF_A_CIRCLE - sector) / 2
    beside = max(math.asin(ratio), min(_NEIGHBOUR, spare))
    radius = _reach(turn.apex, [flat])
    half = sector / 2
    sign = 1 if turn.angle > 0 else -1
    strip = [flat]
    laid, k = 0.0, 1
    while laid < beside:
        width = min(sector, beside - laid)
        for low, high, way in ((-half, -half + width, k), (half - width, half, -k)):
            # the start of the turn after (laid on past the end) and the end of the turn before
            strip += [turn.moved(p, sign * way) for p in _common(flat, _wedge(turn, low, high, radius))]
        laid += width
        k += 1
    regions = [part for source in _joined(strip) for part in _offset_flat(source, amount, kind)]
    if not regions:
        return []
    window = _wedge(turn, -half, half, _reach(turn.apex, regions))
    return [p for r in regions for p in _common(r, window)]


def _flattened(face: Face, kf) -> Face:
    """The face laid out flat through the frame's inverse map (the kernel's develop_edges)"""
    Face = _face_cls()
    u0, u1, _, _ = face._uv_bounds()
    wires = [face.outer_wire()] + list(face.inner_wires())
    # a face going round starts and ends on its seam, half a turn from its middle: its outline is laid out
    # from the start of its range, so that it lies about the middle; its holes, inside the range and so
    # within half a turn of its middle, are laid out about the middle (one where the sides of a band written
    # round meet lies across the seam of the surface, not of the face)
    u_mid = 0.5 * (u0 + u1)
    if face.seams:
        loops = uw.develop(kf, [wires[0].edges()], u0, 32)
        if len(wires) > 1:
            loops += uw.develop(kf, [w.edges() for w in wires[1:]], u_mid, 32)
    else:
        loops = uw.develop(kf, [w.edges() for w in wires], u_mid, 32)
    return Face(Wire(loops[0]), [Wire(loop) for loop in loops[1:]])


# ----------------------------------------------------------------------------- along geodesics

_NO_AREA = TOLERANCE
"""The area under which a flat face is no face"""

_AT_START = 1e-6
"""How far before the start of a period a flat face may begin and still be the copy of that period"""


def _flat_face(pieces) -> Face:
    """A flat region given as the kernel's pieces (loops end to end, outer first) as a face facing up"""
    Face = _face_cls()
    try:
        face = Face(FaceNode(kb_.Sheet(kb_.NK().planar_face(pieces)), 0))
    except KernelError as e:
        raise uw.refusal(e) from None
    return _upward(face)


def _upward(flat: Face) -> Face:
    return flat if flat.normal_at().Z > 0 else flat._flipped()


def _joined(flats: list) -> list:
    """Flat faces joined where they meet or overlap"""
    Face = _face_cls()
    if len(flats) < 2:
        return list(flats)
    return [_upward(Face(g)) for g in _fuse_all([f.wrapped for f in flats])]


def _cut(flat, tools: list) -> list:
    Face = _face_cls()
    if not tools:
        return [flat]
    return [_upward(Face(g)) for g in kb_.faces_boolean("cut", [flat.wrapped], [t.wrapped for t in tools])]


def _common(a, b) -> list:
    Face = _face_cls()
    return [_upward(Face(g)) for g in kb_.faces_boolean("intersect", [a.wrapped], [b.wrapped])]


def _region(points) -> Face:
    """The flat polygon through points"""
    Face = _face_cls()
    return _upward(Face(Wire.make_polygon(points, close=True)))


def _moved(flat, shift):
    from build123d.geometry import Location, Vector

    return flat.moved(Location(Vector(*shift)))


def _boundary_flags(face: Face) -> tuple[list[bool], bool]:
    """For each edge of the face's loops (outer first, in loop order) whether it bounds the face's material - a
    seam edge, in its face twice, does not, nor does a degenerate edge, a pole - and whether the face reaches a
    pole"""
    wires = [face.outer_wire(), *face.inner_wires()]
    edges = [e for w in wires for e in w.edges()]
    keys = [e.wrapped.src[1] if e.wrapped.src is not None else ("own", i) for i, e in enumerate(edges)]
    count: dict = {}
    for k in keys:
        count[k] = count.get(k, 0) + 1
    flags, at_pole = [], False
    for e, k in zip(edges, keys):
        if e.length <= 1e-9:
            at_pole = True
            flags.append(False)
        else:
            flags.append(count[k] == 1)
    return flags, at_pole


def _chained(loop: list, S) -> list:
    """A loop's edges in (u, v), each moved by whole periods to start where the one before ends (both uses of a
    seam edge come on one side of the face; the kernel's geodesic_margin chains its loops so too)"""
    from build123d.geometry import Location, Vector

    out = []
    for edge in loop:
        if out:
            gap = out[-1].position_at(1) - edge.position_at(0)
            shift = [0.0, 0.0]
            for i, on in enumerate((S.u_periodic, S.v_periodic)):
                if on:
                    shift[i] = 2 * math.pi * round((gap.X, gap.Y)[i] / (2 * math.pi))
            if shift != [0.0, 0.0]:
                edge = edge.moved(Location(Vector(shift[0], shift[1], 0)))
        out.append(edge)
    return out


def _offset_geodesic(face: Face, amount: float, kind: Kind, tolerance: float) -> list[Face]:
    """A face on any surface offset by following geodesics (build123d 0.14's algorithm): the ground within the
    amount of its boundary - bands beside its edges and discs about its corners, the kernel's geodesic_margin -
    joined to the face's outline on the work plane (its parameters stretched to lengths) or cut from it, one
    period kept round a surface that closes on itself, and written back onto the surface"""
    if kind != Kind.ARC:
        raise ValueError("only Kind.ARC corners can be made on a surface that does not unroll")
    flags, at_pole = _boundary_flags(face)
    if not any(flags):
        return [face]  # a whole sphere or torus has no boundary to move
    S = face._surf()
    node = face.wrapped
    try:
        pieces, counts = _native.face_uv_boundary(kb_.NK(), node.body._shape, int(node.index), S.definition)
    except KernelError as e:
        raise kb_.refused("uv face", e) from None
    offsets = [0]
    for n in counts[:-1]:
        offsets.append(offsets[-1] + n)
    uv_loops = [_chained(uw.edges_of([[(k, list(v)) for k, v in pcs] for pcs in pieces[a:a + n]]), S)
                for a, n in zip(offsets, counts)]
    for vertex in face.vertices():
        # a vertex where the surface has no length one way is a pole (the kernel keeps no edge there)
        _, s_u, s_v = S.d1(*S.uv_of(tuple(vertex)))
        lengths = sorted((math.hypot(*s_u), math.hypot(*s_v)))
        if lengths[0] <= 1e-7 * lengths[1]:
            at_pole = True
    if at_pole:
        raise ValueError("a face that reaches a pole of its surface cannot be offset within it")
    u0, u1, v0, v1 = face._uv_bounds()
    middle = (0.5 * (u0 + u1), 0.5 * (v0 + v1))
    _, s_u, s_v = S.d1(*middle)
    stretch = (math.hypot(*s_u), math.hypot(*s_v))
    to_work = uw.kernel_frame(uw.XY_PLANE, [stretch[0], 0.0, 0.0, 0.0, stretch[1], 0.0], tolerance)
    Face = _face_cls()
    loops = [uw.write(to_work, loop)[0] for loop in uv_loops]
    flat = _upward(Face(Wire(loops[0]), [Wire(lp) for lp in loops[1:]]))
    try:
        margin = _native.geodesic_margin(kb_.NK(), node.body._shape, int(node.index), S.definition, stretch,
                                         float(amount), float(tolerance))
    except KernelError as e:
        raise uw.refusal(e) from None
    tools = [_flat_face(region) for region in margin]
    turns = []
    if S.u_periodic:
        turns.append(((1.0, 0.0), 2 * math.pi * stretch[0]))
    if S.v_periodic:
        turns.append(((0.0, 1.0), 2 * math.pi * stretch[1]))
    box = flat.bounding_box()
    size = (box.max.X - box.min.X, box.max.Y - box.min.Y)
    round_it = [size[0] * a[0] + size[1] * a[1] >= length - _AT_START for a, length in turns]
    flats = [flat]
    for (axis, length), whole in zip(turns, round_it):
        if whole:
            # round a turn the face goes all the way round, its turns either side join it into a strip
            # and the margin of its boundary beyond the seam is that of the turn before and after
            reach = 1 + math.ceil(abs(amount) / length)
            tools = [_moved(t, (axis[0] * k * length, axis[1] * k * length, 0)) for t in tools
                     for k in range(-reach, reach + 1)]
            flats = [_moved(f, (axis[0] * k * length, axis[1] * k * length, 0)) for f in flats
                     for k in range(-reach, reach + 1)]
    flat = _joined(flats) if len(flats) > 1 else flats
    regions = [r for f in flat for r in _reshaped(f, tools, amount, turns, round_it)] if len(flat) > 1 \
        else _reshaped(flat[0], tools, amount, turns, round_it)
    ended = False
    if amount > 0:
        covered = _within_the_surface(regions, S, stretch, middle)
        ended = abs(sum(r.area for r in regions) - sum(r.area for r in covered)) > _NO_AREA
        regions = covered
    frame = UVFrame(face, uw._from6([1 / stretch[0], 0.0, 0.0, 0.0, 1 / stretch[1], 0.0]), tolerance)
    faces = [w for region in regions for w in frame.write_face(region)]
    boundary = [e for e, f in zip([e for w in [face.outer_wire(), *face.inner_wires()] for e in w.edges()], flags) if f]
    _prove(boundary, faces, amount, ended)
    return faces


def _reshaped(flat, tools, amount, turns, round_it) -> list:
    margin = _joined(tools)
    if amount > 0:
        regions = _joined([flat, *margin])
    else:
        regions = _cut(flat, margin)
    for turn, whole in zip(turns, round_it):
        axis, length = turn
        if not whole:
            reach = 1 + math.ceil(abs(amount) / length)
            regions = _joined([_moved(r, (axis[0] * k * length, axis[1] * k * length, 0)) for r in regions
                               for k in range(-reach, reach + 1)])
        regions = _one_period(regions, turn)
    if len(turns) == 2:
        regions = _cut_at_the_other_seam(regions, turns)
    return regions


def _along(box, axis) -> tuple[float, float]:
    return (box.min.X * axis[0] + box.min.Y * axis[1], box.max.X * axis[0] + box.max.Y * axis[1])


def _window(regions, axis, start, length):
    across = (axis[1], axis[0])
    lows = [_along(r.bounding_box(), across)[0] for r in regions]
    highs = [_along(r.bounding_box(), across)[1] for r in regions]
    low, high = min(lows) - 1.0, max(highs) + 1.0

    def at(a, c):
        return (axis[0] * a + across[0] * c, axis[1] * a + across[1] * c, 0)

    return _region([at(start, low), at(start + length, low), at(start + length, high), at(start, high)])


def _one_period(regions, turn) -> list:
    """One period's worth of flat regions that repeat every period along the turn"""
    axis, length = turn
    start = 0.0
    window = _window(regions, axis, start, length) if regions else None
    pieces = []
    for region in regions:
        low, high = _along(region.bounding_box(), axis)
        if high - low >= length - _AT_START and _common(region, _moved(region, (axis[0] * length, axis[1] * length, 0))):
            pieces += _common(region, window)
        elif start - _AT_START <= low < start + length - _AT_START:
            pieces.append(region)
    return pieces


def _cut_at_the_other_seam(regions, turns) -> list:
    """Regions on a torus that go all the way round one way, cut where they cross the other seam"""
    pieces = []
    for region in regions:
        parts = [region]
        box = region.bounding_box()
        for (axis, length), (other, period) in zip(turns, turns[::-1]):
            low_a, high_a = _along(box, axis)
            if high_a - low_a < length - _AT_START:
                continue
            low, high = _along(box, other)
            crossed = [k for k in range(math.ceil(low / period), math.ceil(high / period))
                       if low + _AT_START < k * period < high - _AT_START]
            if crossed:
                parts = [p for k in (crossed[0] - 1, *crossed)
                         for p in _common(region, _window([region], other, k * period, period))]
        pieces += parts
    return pieces


def _within_the_surface(regions, S, stretch, middle) -> list:
    """Regions kept to the part of the work plane the surface covers; reaching a pole is refused"""
    (ua, ub), (va, vb) = S.natural_range()
    periodic = (S.u_periodic, S.v_periodic)
    limits = ((ua, ub), (va, vb))
    for index, axis in enumerate(((1.0, 0.0), (0.0, 1.0))):
        if periodic[index] or not regions:
            continue
        across = (axis[1], axis[0])
        scale = stretch[index]
        for limit, inwards in ((limits[index][0], 1.0), (limits[index][1], -1.0)):
            if not math.isfinite(limit) or abs(limit) > 1e99:
                continue
            boxes = [r.bounding_box() for r in regions]
            reached = any((_along(b, axis)[0] - limit * scale) * inwards <= _AT_START
                          or (_along(b, axis)[1] - limit * scale) * inwards <= _AT_START for b in boxes)
            if not reached:
                continue
            at = (limit, middle[1]) if index == 0 else (middle[0], limit)
            _, s_u, s_v = S.d1(*at)
            lengths = (math.hypot(*s_u), math.hypot(*s_v))
            if lengths[1 - index] <= 1e-9 * stretch[1 - index]:
                raise ValueError("the offset reaches a pole of the surface")
            low = min(_along(b, across)[0] for b in boxes) - 1.0
            high = max(_along(b, across)[1] for b in boxes) + 1.0
            far = max(_along(b, axis)[1] - _along(b, axis)[0] for b in boxes) + 1.0
            near = limit * scale

            def at2(a, c):
                return (axis[0] * a + across[0] * c, axis[1] * a + across[1] * c, 0)

            covered = _region([at2(near, low), at2(near, high), at2(near + inwards * 3 * far, high),
                               at2(near + inwards * 3 * far, low)])
            regions = [p for r in regions for p in _common(r, covered)]
    return regions


# ----------------------------------------------------------------------------- checking a result


def _not_built() -> RuntimeError:
    return RuntimeError("the offset could not be built: the booleans behind it left something that is not the "
                        "offset")


def _boundary(face: Face) -> tuple[list[Edge], bool]:
    """The face's boundary edges (seam edges, used twice, left out) and whether it has a seam"""
    seams = face.seams
    keys = {tuple(round(c, 7) for c in s.position_at(0.5)) for s in seams}
    edges = [e for e in face.edges() if tuple(round(c, 7) for c in e.position_at(0.5)) not in keys]
    return edges, bool(seams)


def _prove(boundary: list[Edge], faces: list[Face], amount: float, ended: bool) -> None:
    """Check that faces are the offset of a boundary: their outline lies about the amount from it, and they do
    not overlap.

    Raises:
        RuntimeError: the faces are not the offset
    """
    if not all(face.is_valid for face in faces):
        raise _not_built()
    points = []
    for face in faces:
        for edge in _boundary(face)[0]:
            point = edge.position_at(0.5)
            touched = [other for other in faces if other is not face and other.distance_to(point) < TOLERANCE]
            if not touched:
                points.append(point)
            elif any(all(wire.distance_to(point) > TOLERANCE for wire in other.wires()) for other in touched):
                raise _not_built()
    distance = abs(amount)
    for point in points[:: max(1, len(points) // 48)]:
        away = min(e.distance_to(point) for e in boundary)
        if away > 1.2 * distance + TOLERANCE or (not ended and away < distance / 2):
            raise _not_built()


def _kernel_try(wire: Wire, distance: float, kind: Kind):
    """The planar offset of one wire (a refusal raises)"""
    return [wire.offset_2d(distance, kind=kind)]

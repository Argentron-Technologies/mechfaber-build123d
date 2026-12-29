"""
build123d topology: surface geometry of faces, on ICadKernel.

The parameterisation build123d's Face API speaks in (position_at, normal_at, location_at, derivative_at,
param_at_point, UV bounds) is the kernel's (``mechfaber_cad_kernel._native``):

- ``face_surface_def`` gives a face's surface in build123d's parameterisation with its outward sense: planes,
  cylinders, cones, spheres and tori in OCCT's ElSLib conventions (u the angle about the axis from the frame's
  x direction, v the height / generator distance / latitude / tube angle; a plane's (u, v) along its frame's x
  and y), every other surface as the face's own NURBS;
- ``surface_eval`` / ``surface_params`` / ``FlatFrame.surface_uv`` evaluate and invert it (batched);
- ``face_uv_bounds`` gives OCCT's BRepTools::UVBounds of the face's boundary and its seams;
- ``points_on_face`` / ``face_normals_at`` / ``distances`` answer point queries against the face.

This module only packs arguments, calls the kernel and wraps results. A plane's frame is not part of the
kernel's face: faces build123d makes itself from a Plane or from wires record the frame upstream gives them
(the plane's own, or the frame OCCT derives from the normal), carried through transforms; faces read from a
solid get the kernel's default (OCCT's frame of the canonical normal).

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional, Sequence

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel.errors import KernelError

from build123d._knodes import FaceNode

from . import _bridge as kb_
from . import _kgeom as kg

_KIND = {1: "plane", 2: "cylinder", 3: "cone", 4: "sphere", 5: "torus", 6: "nurbs"}
_DERIV = {(0, 0): "points", (1, 0): "du", (0, 1): "dv", (2, 0): "duu", (1, 1): "duv", (0, 2): "dvv"}


def _nk() -> Any:
    return kb_.NK()


# ----------------------------------------------------------------------------- surfaces


class NurbsData:
    """The numbers of a face's NURBS as the kernel stores them (no evaluation here): rows of homogeneous control
    points along u, knots, ranges."""

    def __init__(self, data: Sequence[float], ranges: Sequence[float]):
        self.rational = bool(data[0])
        self.nu, self.nv, nuk, nvk = int(data[1]), int(data[2]), int(data[3]), int(data[4])
        self.uk = list(data[5:5 + nuk])
        self.vk = list(data[5 + nuk:5 + nuk + nvk])
        g0 = 5 + nuk + nvk
        self.grid = [[tuple(data[g0 + 4 * (i * self.nv + j): g0 + 4 * (i * self.nv + j) + 4]) for j in range(self.nv)]
                     for i in range(self.nu)]
        self.u_range = (ranges[0], ranges[1])
        self.v_range = (ranges[2], ranges[3])


class Surf:
    """The parameterised surface of one face (a kernel ``SurfaceDef``: kind, numbers, outward sense): value /
    derivatives / normal / inverse / curvatures are kernel calls.

    kind: plane | cylinder | cone | sphere | torus | nurbs; (O, X, Y, Z) its frame, r / R / a its radius / major
    radius / semi-angle; nurbs: the NURBS numbers. ``sense`` is True when the face's outward normal is
    S_u x S_v."""

    u_period = v_period = 6.283185307179586

    def __init__(self, definition: tuple, info: Optional[dict] = None):
        kind, data, sense = definition
        self.definition = (int(kind), list(data), bool(sense))
        self.kind = _KIND[int(kind)]
        self.sense = bool(sense)
        if info is None:
            info = _native.surface_info(_nk(), self.definition)
        self._ranges = info["ranges"]
        self.u_periodic, self.v_periodic = info["periodic"]
        self.extrusion = info["extrusion"]
        self.nurbs: Optional[NurbsData] = None
        self.O = self.X = self.Y = (0.0, 0.0, 0.0)
        self.Z = tuple(info["axis"])
        self.r = self.R = self.a = 0.0
        if self.kind == "nurbs":
            self.nurbs = NurbsData(data, self._ranges)
            return
        self.O, self.X, self.Y = tuple(data[0:3]), tuple(data[3:6]), tuple(data[6:9])
        if self.kind in ("cylinder", "sphere"):
            self.r = data[9]
        elif self.kind == "cone":
            self.r, self.a = data[9], data[10]
        elif self.kind == "torus":
            self.R, self.r = data[9], data[10]

    def flipped(self) -> "Surf":
        k, d, s = self.definition
        return Surf((k, d, not s))

    def natural_range(self):
        """((u0, u1), (v0, v1)) of the whole surface (inf for unbounded directions)"""
        r = self._ranges
        return (r[0], r[1]), (r[2], r[3])

    # ---- evaluation (batched; the one-point forms below call these)
    def evaluate(self, uvs: Sequence) -> dict:
        """{"points", "du", "dv", "duu", "duv", "dvv", "normals" (n, 3), "k_min", "k_max" (n,)} at (u, v) pairs"""
        return _native.surface_eval(_nk(), self.definition, [tuple(q) for q in uvs])

    def values(self, uvs: Sequence) -> list[tuple]:
        return [tuple(p) for p in self.evaluate(uvs)["points"].tolist()]

    def normals(self, uvs: Sequence) -> list[tuple]:
        return [tuple(p) for p in self.evaluate(uvs)["normals"].tolist()]

    def uvs_of(self, points: Sequence, near: Optional[tuple] = None, chain: bool = False) -> list[tuple]:
        """(u, v) of the surface points nearest each point (principal values on periodic directions)"""
        uv = _native.FlatFrame.surface_uv(_nk(), self.definition, [tuple(p) for p in points],
                                          near=None if near is None else tuple(near), chain=chain)
        return [tuple(q) for q in uv.tolist()]

    def _one(self, u: float, v: float) -> dict:
        return self.evaluate([(u, v)])

    def dn(self, u: float, v: float, i: int, j: int) -> tuple:
        """d^(i+j) S / du^i dv^j (i = j = 0: the point; i + j <= 2)"""
        key = _DERIV.get((i, j))
        if key is None:
            raise kb_.unsupported(f"surface derivative of order ({i}, {j})")
        return tuple(self._one(u, v)[key][0].tolist())

    def value(self, u: float, v: float) -> tuple:
        return self.dn(u, v, 0, 0)

    def d1(self, u: float, v: float):
        e = self._one(u, v)
        return tuple(e["points"][0].tolist()), tuple(e["du"][0].tolist()), tuple(e["dv"][0].tolist())

    def d2(self, u: float, v: float):
        """(P, Su, Sv, Suu, Suv, Svv)"""
        e = self._one(u, v)
        return tuple(tuple(e[k][0].tolist()) for k in ("points", "du", "dv", "duu", "duv", "dvv"))

    def normal(self, u: float, v: float) -> tuple:
        return tuple(self._one(u, v)["normals"][0].tolist())

    def natural_normal(self, u: float, v: float) -> tuple:
        """S_u x S_v, unit (a limit near degenerate points)"""
        k, d, _ = self.definition
        return tuple(_native.surface_eval(_nk(), (k, d, True), [(u, v)])["normals"][0].tolist())

    def uv_of(self, p, near: Optional[tuple] = None) -> tuple[float, float]:
        return self.uvs_of([p], near)[0]

    def curvatures(self, u: float, v: float) -> Optional[tuple[float, float]]:
        """(k_min, k_max) signed against the natural normal (positive bends toward it), None if degenerate"""
        e = self._one(u, v)
        k0, k1 = float(e["k_min"][0]), float(e["k_max"][0])
        return None if k0 != k0 else (k0, k1)  # the kernel gives NaN where degenerate


# ----------------------------------------------------------------------------- plane frames / orientation flags

# Faces build123d made itself carry the frame (and an orientation flip for curved faces) upstream gives them.
# Bodies have no weak references, so entries are keyed by the handle's own number (body_id, never reused) and
# checked against the face's area and centroid before use. A frame is ("F", X, Y), or ("N", normal): OCCT's
# frame for that normal.
_FRAMES: "OrderedDict[int, tuple]" = OrderedDict()
_FRAMES_MAX = 50000


def _fingerprint(body: Any) -> tuple:
    try:
        props = [(f.area, f.center) for f in body._faces]
    except KernelError:
        return ()
    return tuple((round(a, 9), tuple(round(c, 7) for c in cen)) for a, cen in props)


def set_attrs(body: Any, frame: Optional[tuple] = None, rev: Optional[bool] = None,
              ext: Optional[tuple] = None, normal: Optional[tuple] = None) -> None:
    """Record a plane frame ((X, Y) of the face's surface, or the normal OCCT frames it about), an orientation
    flip and / or the direction of a surface of linear extrusion on a one-face sheet"""
    h = kb_.body_id(body)
    old = _FRAMES.get(h)
    fp = _fingerprint(body)
    fr, rv, ex = (old[1], old[2], old[3]) if old is not None and old[0] == fp else (None, False, None)
    if frame is not None:
        fr = tuple(frame) if frame[0] in ("F", "N", "A") else ("F", tuple(frame[0]), tuple(frame[1]))
    if normal is not None:
        fr = ("N", tuple(normal))
    if rev is not None:
        rv = bool(rev)
    if ext is not None:
        ex = tuple(ext)
    _FRAMES[h] = (fp, fr, rv, ex)
    _FRAMES.move_to_end(h)
    while len(_FRAMES) > _FRAMES_MAX:
        _FRAMES.popitem(last=False)


def get_attrs(body: Any) -> tuple[Optional[tuple], bool]:
    """(plane frame or None, reversed flag) recorded for a one-face sheet"""
    e = _FRAMES.get(kb_.body_id(body))
    if e is None:
        return None, False
    if e[0] != _fingerprint(body):
        _FRAMES.pop(kb_.body_id(body), None)
        return None, False
    return e[1], e[2]


def note_extrusion(body: Any, d) -> None:
    set_attrs(body, ext=d)


def extrusion_of(node: FaceNode, recorded_only: bool = False) -> Optional[tuple]:
    """("E", direction) for a surface of linear extrusion, ("R", origin, axis) for a surface of revolution
    build123d made, else None. Extrusions are recognised by the kernel from the NURBS itself"""
    P = node.body
    if len(P._faces) == 1:
        e = _FRAMES.get(kb_.body_id(P))
        if e is not None and e[3] is not None and e[0] == _fingerprint(P):
            return e[3]
    if recorded_only:
        return None
    S = surf(node)
    if S.kind != "nurbs" or S.extrusion is None:
        return None
    return ("E", tuple(S.extrusion))


def _propagate(src: Any, dst: Any, m4) -> None:
    """Carry a recorded frame / flip / extrusion from a body to its transformed copy (directions and points
    moved by the kernel's placement arithmetic)."""
    e = _FRAMES.get(kb_.body_id(src))
    if e is None or e[0] != _fingerprint(src):
        return
    _, fr, rv, ex = e
    if fr is not None and fr[0] == "N":
        # OCCT moves the plane's whole frame: the X it chose about the normal moves with it
        from build123d._gp import _auto_x  # pylint: disable=import-outside-toplevel

        n = tuple(fr[1])
        x = _auto_x(n).tup()
        fr = ("F", x, (n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0]))
    # ("A", origin, axis): the axis OCCT's surface of revolution stands on (a point and a direction)
    dirs = [fr[2]] if fr is not None and fr[0] == "A" else (list(fr[1:]) if fr is not None else [])
    pts = [fr[1]] if fr is not None and fr[0] == "A" else []
    if ex is not None:
        dirs.append(ex[1] if ex[0] == "E" else ex[2])
        if ex[0] == "R":
            pts.append(ex[1])
    md, mp = _native.transform_values(_nk(), kb_._placement(m4), [tuple(d) for d in dirs], [tuple(p) for p in pts])
    md = [tuple(d) for d in md]
    mp = [tuple(p) for p in mp]
    nf = None
    if fr is not None and fr[0] == "A":
        nf = ("A", mp[0], md[0])
        md, mp = md[1:], mp[1:]
    elif fr is not None:
        nf = (fr[0], *md[:len(fr) - 1])
        md = md[len(fr) - 1:]
    nex = None
    if ex is not None:
        nex = ("E", md[0]) if ex[0] == "E" else ("R", tuple(mp[0]), md[0])
    set_attrs(dst, nf, rv, nex)


def _install_transform_hook() -> None:
    """Carry recorded frames / flips through transforms (the bridge moves a face by moving its sheet)"""
    orig = kb_.transform_body
    if getattr(orig, "_carries_face_attrs", False):
        return

    def transform_body(P: Any, m4):
        out = orig(P, m4)
        if kb_.body_id(P) not in _FRAMES and isinstance(P, kb_.Sheet) and P._shape.counts()["faces"] == 1:
            # OCCT moves a plane's frame with it: a planar face with the kernel's default frame keeps that
            # frame, moved (a mirror turns it over, which is what makes the face REVERSED)
            S = surf(FaceNode(P, 0))
            if S.kind == "plane":
                set_attrs(P, (tuple(S.definition[1][3:6]), tuple(S.definition[1][6:9])))
        if kb_.body_id(P) in _FRAMES:
            _propagate(P, out, m4)
        return out

    transform_body._carries_face_attrs = True  # type: ignore[attr-defined]
    kb_.transform_body = transform_body


_install_transform_hook()


# ----------------------------------------------------------------------------- per-face surface and bounds

def _cached(node: FaceNode, key: str, fn):
    """A value worked out once per face node, kept on the node: it lives exactly as long as the node. (A module
    cache of the last 512 nodes held each node, and through it its whole kernel body, alive after the shapes were
    gone: ~500 MB after one large part's build.)"""
    d = node._memo
    if d is None:
        d = node._memo = {}
    if key not in d:
        d[key] = fn()
    return d[key]


def _attrs_of(node: FaceNode) -> tuple[Optional[tuple], bool]:
    P = node.body
    if len(P._faces) != 1:
        return face_frames(P).get(node.index), False
    return get_attrs(P)


# the plane frames of faces of several-face bodies: a face keeps the frame it was made with through the
# operations that keep its surface (sewing, taking faces out), as OCCT's faces share their Geom_Plane
_FACE_FRAMES: "OrderedDict[int, tuple]" = OrderedDict()


def face_frames(body: Any) -> dict:
    """{face index: plane frame} recorded for a body of several faces"""
    e = _FACE_FRAMES.get(kb_.body_id(body))
    if e is None:
        return {}
    if e[0] != _fingerprint(body):
        _FACE_FRAMES.pop(kb_.body_id(body), None)
        return {}
    return e[1]


def frame_of(node: FaceNode) -> Optional[tuple]:
    """The plane frame recorded for a face (of a one-face sheet or of a body of several faces)"""
    return _attrs_of(node)[0]


def carry_frames(dst: Any, pairs: Sequence[tuple[Optional[tuple], int]]) -> None:
    """Record on ``dst`` the frames of the faces it continues unchanged: (frame, face index of dst) pairs"""
    frames = {i: fr for fr, i in pairs if fr is not None}
    if not frames:
        return
    if len(dst._faces) == 1:
        if 0 in frames:
            set_attrs(dst, frames[0])
        return
    h = kb_.body_id(dst)
    _FACE_FRAMES[h] = (_fingerprint(dst), frames)
    _FACE_FRAMES.move_to_end(h)
    while len(_FACE_FRAMES) > _FRAMES_MAX:
        _FACE_FRAMES.popitem(last=False)


def carry_frames_by_lineage(dst: Any, sources: Sequence[Any], lineage: dict) -> None:
    """Carry the frames of the operands' faces to the result faces an operation's lineage says they became
    unchanged in surface (``modified``: sewing and taking faces out keep every surface)"""
    frames = []
    for (operand, kind, index), out in lineage["modified"]:
        if kind != "face" or len(out) != 1 or operand >= len(sources):
            continue
        src = sources[operand]
        fr = get_attrs(src)[0] if len(src._faces) == 1 else face_frames(src).get(index)
        if fr is not None:
            frames.append((fr, out[0]))
    carry_frames(dst, frames)


def surf(node: FaceNode) -> Surf:
    return _cached(node, "surf", lambda: _make_surf(node))


def _bundle(node: FaceNode) -> tuple:
    """(Surf, uv bounds) of a face: its surface definition, the surface's ranges and the face's (u, v) bounds in
    one kernel call - for every face of a body at once (cached on the body) when no face of it carries a frame
    build123d gave it"""
    P = node.body
    frame, rev = _attrs_of(node)
    if frame is None and not rev:
        hit = P._cache.get("b3d_surf_bundle")
        if hit is None:
            try:
                got = _native.face_surface_bundle(_nk(), P._shape, list(range(len(P._faces))))
            except KernelError as e:
                raise kb_.refused("face", e) from None
            hit = P._cache["b3d_surf_bundle"] = [(Surf(d, info), b) for d, info, b in got]
        return hit[node.index]
    plane_frame = (frame[1], frame[2]) if frame is not None and frame[0] == "F" else None
    plane_normal = frame[1] if frame is not None and frame[0] == "N" else None
    try:
        ((d, info, b),) = _native.face_surface_bundle(_nk(), P._shape, [int(node.index)], plane_frame, plane_normal)
    except KernelError as e:
        raise kb_.refused("face", e) from None
    S = Surf(d, info)
    # a curved face build123d reversed itself (a planar one is rebuilt reversed instead)
    if rev and S.kind != "plane":
        S = S.flipped()
        try:
            b = _native.face_uv_bounds(_nk(), P._shape, int(node.index), S.definition)
        except KernelError as e:
            raise kb_.refused("face", e) from None
    return S, b


def _make_surf(node: FaceNode) -> Surf:
    return _cached(node, "bundle", lambda: _bundle(node))[0]


def _bounds(node: FaceNode) -> tuple:
    return _cached(node, "bundle", lambda: _bundle(node))[1]


def uv_bounds(node: FaceNode) -> tuple[float, float, float, float]:
    """OCCT's BRepTools::UVBounds of the face (the kernel's face_uv_bounds)"""
    return tuple(_bounds(node)[0])


def seam_values(node: FaceNode) -> tuple[Optional[float], Optional[float]]:
    """(u, v) of the face's seam edges on a periodic surface: a u-seam is a line of constant u"""
    _, su, sv = _bounds(node)
    return su, sv


def params_of(node: FaceNode, points: Sequence) -> list[tuple[float, float, float]]:
    """(u, v, gap) of points: kernel parameters nearest the middle of the face's range on periodic directions"""
    r = _native.surface_params(_nk(), surf(node).definition, [tuple(p) for p in points], uv_bounds(node))
    return [tuple(q) for q in r.tolist()]


def param_of(node: FaceNode, p) -> tuple[float, float, float]:
    return params_of(node, [p])[0]


def on_material_many(node: FaceNode, points: Sequence, tol: float = 0.0) -> list[bool]:
    """Whether each point is on the face (its material, the boundary included), or within tol of it"""
    try:
        return list(_native.points_on_face(_nk(), node.body._shape, int(node.index), [tuple(p) for p in points],
                                           float(tol)))
    except KernelError as e:
        raise kb_.refused("face", e) from None


def point_on_face(node: FaceNode, p, tol: float) -> bool:
    """Is the point on the face (its material, the boundary included) within tol?"""
    return on_material_many(node, [p], tol)[0]


def on_material(node: FaceNode, p) -> bool:
    return on_material_many(node, [p])[0]


def boundary_distances(node: FaceNode, points: Sequence) -> list[float]:
    """Distances from points to the face's boundary edges (the kernel's distances to curves)"""
    curves = [list(e.pieces) for lp in kb_.face_loops(node) for e in lp]
    return list(_nk().distances(("curves", curves), [tuple(p) for p in points]).tolist())


def boundary_distance(node: FaceNode, p) -> float:
    return boundary_distances(node, [p])[0]


def normals_at(node: FaceNode, points: Sequence) -> list[tuple]:
    """The face's outward normals at (the surface points nearest) points"""
    try:
        r = _native.face_normals_at(_nk(), node.body._shape, int(node.index), [tuple(p) for p in points])
    except KernelError as e:
        raise kb_.refused("face", e) from None
    return [tuple(n) for n in r.tolist()]


def spline_edge(points, closed: bool = False):
    """An Edge interpolating points (a cubic through them by the kernel); closed: back to the first point"""
    from build123d._knodes import EdgeNode

    from .one_d import Edge

    pts = [[float(c) for c in tuple(p)[:3]] for p in points]
    if closed and pts[0] != pts[-1]:
        pts.append(list(pts[0]))
    piece = kg.interpolate(pts, 3 if len(pts) > 3 else len(pts) - 1, None, None)
    return Edge(EdgeNode([piece]))

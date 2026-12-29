"""
The fork's kernel body: an ICadKernel shape handle (``mechfaber_cad_kernel._native.Shape``) with the
record interface the topology layer reads (``_faces`` / ``_edges`` records, ``_loops()``,
``_edge_curve_data()``, ``vertices()``, ``volume``, ``bbox``, ...), and the active kernel's ICadKernel
instance (``kernel()``).

Topology comes from the handle's batched columns and CSR adjacency, fetched once per body (one call: face,
edge and vertex columns with adjacency; edge curve pieces on demand); B-spline faces and edges that are planes,
extruded arcs, circles, ellipses or lines are named so by the kernel (``spline_recognition``, one call, only
for a body that has any). Indices are the handle's (the record's canonical order).

Nothing here (or anywhere in the fork) reaches the old engine: a body holds a native handle only.

Part of the faber backend of build123d (Apache-2.0, as build123d).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from mechfaber_cad_kernel import _native
from mechfaber_cad_kernel import registry as _registry


_SURF = {1: "plane", 2: "cylinder", 3: "cone", 4: "sphere", 5: "torus"}
# ----------------------------------------------------------------------------- the active kernel

_KERNEL: dict[str, Any] = {}
_SELECTED: list[Optional[str]] = [None]


def kernel_id() -> str:
    """The active kernel's id: use_kernel()'s, else mechfaber_cad_kernel's default (MECHFABER_CAD_KERNEL, else
    the default adapter)."""
    return _SELECTED[0] or _registry.default_id()


def kernel() -> Any:
    """The ICadKernel instance of the active kernel (mechfaber_cad_kernel._native)."""
    kid = kernel_id()
    k = _KERNEL.get(kid)
    if k is None:
        k = _KERNEL[kid] = _native.select(kid)
    return k


def use_kernel(kernel_id_: str) -> Any:
    """Make kernel_id_ the active kernel (loaded now, so an unknown one fails here)."""
    k = _KERNEL.get(kernel_id_) or _native.select(kernel_id_)
    _KERNEL[kernel_id_] = k
    _SELECTED[0] = kernel_id_
    return k


def is_native(h: Any) -> bool:
    return isinstance(h, _native.Shape)


# ----------------------------------------------------------------------------- records

@dataclass(frozen=True)
class Key:
    """A face's surface as the records name it: kind, origin (plane: a point; axis kinds: an axis point; sphere:
    the centre; other: the centroid), direction (plane: the outward normal; axis kinds: the axis, canonical
    sign), radius, extra (cone half-angle, torus minor radius), concave (material outside the surface)."""

    kind: str
    origin: tuple
    direction: tuple
    radius: float = 0.0
    extra: float = 0.0
    concave: bool = False


@dataclass
class FaceRec:
    """A face of a body as the topology layer reads it (the old engine's record fields)."""

    index: int
    kind: str                      # plane cylinder cone sphere torus bspline
    normal: Optional[tuple]        # outward, planes only
    area: float
    center: tuple
    edges: list = field(default_factory=list)
    loops: list = field(default_factory=list)   # [(edge, forward)] per loop
    name: str = ""
    axis: Optional[tuple] = None
    axis_point: Optional[tuple] = None
    radius: Optional[float] = None
    key: Optional[Key] = None
    rev: bool = False              # the kernel face runs against its surface (loops are kept in its sense)


@dataclass
class EdgeRec:
    """An edge of a body as the topology layer reads it."""

    index: int
    kind: str                      # line circle arc ellipse bspline other
    length: float
    center: tuple
    faces: list
    vertices: tuple
    d: Optional[float] = None
    direction: Optional[tuple] = None   # lines
    circle_center: Optional[tuple] = None
    name: str = ""
    seam: bool = False


class BBox:
    __slots__ = ("min", "max")

    def __init__(self, mn, mx) -> None:
        self.min, self.max = tuple(mn), tuple(mx)

    @property
    def size(self) -> tuple:
        return tuple(b - a for a, b in zip(self.min, self.max))

    @property
    def center(self) -> tuple:
        return tuple((a + b) / 2 for a, b in zip(self.min, self.max))


def _canon(d):
    for c in d:
        if abs(c) > 1e-9:
            return tuple(d) if c > 0 else tuple(-x for x in d)
    return tuple(d)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _radial(p, o, a):
    rel = _sub(p, o)
    t = _dot(rel, a)
    return (rel[0] - a[0] * t, rel[1] - a[1] * t, rel[2] - a[2] * t)


def _norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _rows(csr) -> list[list[int]]:
    off = csr["offsets"].tolist()
    items = csr["items"].tolist()
    return [items[off[i]:off[i + 1]] for i in range(len(off) - 1)]


def _orient_rows(csr) -> list[list[int]]:
    off = csr["offsets"].tolist()
    o = csr["orient"].tolist()
    return [o[off[i]:off[i + 1]] for i in range(len(off) - 1)]


class FaceSurfs:
    """A body's face surface definitions (one ICadKernel call), as mechfaber_cad_kernel.types values on demand."""

    def __init__(self, shape: Any) -> None:
        d = shape.face_surfaces()
        self.kind = d["kind"].tolist()
        self.off = d["data_offsets"].tolist()
        self.data = d["data"]
        self.pkind = d["param_kind"].tolist()
        self.poff = d["param_offsets"].tolist()
        self.pdata = d["param_data"]
        self.dom = d["domain"].tolist()
        self._s: dict = {}

    @staticmethod
    def _decode(kind: int, v: list) -> Any:
        from mechfaber_cad_kernel import types as kt

        if kind in (1, 2, 3, 4, 5):
            o, x, y = tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:9])
            z = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
            n = _norm(z)
            z = (z[0] / n, z[1] / n, z[2] / n) if n > 0 else z
            if kind == 1:
                return kt.Plane(o, z)
            if kind == 2:
                return kt.Cylinder(o, z, x, v[9])
            if kind == 3:
                return kt.Cone(o, z, x, v[9], v[10])
            if kind == 4:
                return kt.Sphere(o, z, x, v[9])
            return kt.Torus(o, z, x, v[9], v[10])
        if kind == 6:
            rational, nu, nv, nuk, nvk = bool(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4])
            uk = v[5:5 + nuk]
            vk = v[5 + nuk:5 + nuk + nvk]
            g0 = 5 + nuk + nvk
            grid = [[tuple(v[g0 + 4 * (i * nv + j): g0 + 4 * (i * nv + j) + 4]) for j in range(nv)] for i in range(nu)]
            if rational:
                return kt.NurbsSurface(True, None, [list(map(list, r)) for r in grid], uk, vk)
            return kt.NurbsSurface(False, [[list(q[:3]) for q in r] for r in grid], None, uk, vk)
        return kt.OtherSurface()

    def surface(self, i: int) -> Any:
        hit = self._s.get(i)
        if hit is None:
            hit = self._s[i] = self._decode(self.kind[i], self.data[self.off[i]:self.off[i + 1]].tolist())
        return hit

    def param(self, i: int) -> Any:
        if self.pkind[i] != 6:
            return None
        return self._decode(6, self.pdata[self.poff[i]:self.poff[i + 1]].tolist())

    def domain(self, i: int):
        u0, u1, v0, v1 = self.dom[i]
        return [[u0, u1], [v0, v1]]


def ktopo(P: Any) -> dict:
    """The body's ICadKernel topology bundle (columns and adjacency), fetched once per body."""
    hit = P._cache.get("b3d_ktopo")
    if hit is None:
        hit = P._cache["b3d_ktopo"] = P._shape.topology()
    return hit


def face_info(P: Any, i: int) -> Any:
    """mechfaber_cad_kernel.types.FaceInfo of face i of a fork body (surface definition, sense, loops in the
    surface's sense, NURBS parameterisation, domain) from ICadKernel's columns."""
    from mechfaber_cad_kernel import types as kt

    cache = P._cache
    faces = P._faces
    surfs = cache.get("b3d_fsurf")
    if surfs is None:
        surfs = cache["b3d_fsurf"] = FaceSurfs(P._shape)
    infos = cache.setdefault("b3d_finfo", {})
    hit = infos.get(i)
    if hit is None:
        fr = faces[i]
        ori = cache.get("b3d_orient")
        if ori is None:
            ori = cache["b3d_orient"] = ktopo(P)["faces"]["orientation"].tolist()
        loops = tuple(tuple((e, bool(f)) for e, f in lp) for lp in fr.loops)
        hit = infos[i] = kt.FaceInfo(surfs.surface(i), ori[i] > 0, loops, surfs.param(i),
                                     tuple(tuple(x) for x in surfs.domain(i)))
    return hit


def records(shape: Any, cache: Any = None):
    """(FaceRecs, EdgeRecs, vertices) of a native shape, from its columns and adjacency (and, for a body with
    B-spline faces or edges, the kernel's recognition of them)."""
    topo = shape.topology()  # one call: face / edge / vertex columns and adjacency
    fc, ec, adj = topo["faces"], topo["edges"], topo["adjacency"]
    if cache is not None:
        cache["b3d_ktopo"] = topo
    verts = [tuple(p) for p in topo["vertices"].tolist()]
    nf = int(fc["count"])
    kinds = fc["surface_kind"].tolist()
    area = fc["area"].tolist()
    cen = fc["centroid"].tolist()
    nrm = fc["normal"].tolist()
    ori = fc["orientation"].tolist()
    uvp = fc["uv_center_point"].tolist()
    rad2 = fc["radius2"].tolist()
    half = fc["half_angle"].tolist()
    fo = fc["frame_origin"].tolist()
    fa = fc["frame_axis"].tolist()
    rad = fc["radius"].tolist()
    face_wires = _rows(adj["face_wires"])
    wire_edges = _rows(adj["wire_edges"])
    wire_or = _orient_rows(adj["wire_edges"])
    ne = int(ec["count"])
    ck = ec["curve_kind"].tolist()
    rec = topo["recognition"]   # the kernel's names for B-spline faces and edges (same crossing)
    faces = []
    for i in range(nf):
        kind = _SURF.get(kinds[i], "bspline")
        normal = axis = axis_point = radius = None
        c = tuple(cen[i])
        out_n = tuple(nrm[i])
        if kind == "plane":
            normal = out_n
            key = Key("plane", tuple(fo[i]), normal)
        elif kind in ("cylinder", "cone"):
            z = tuple(fa[i])
            axis, axis_point, radius = _canon(z), tuple(fo[i]), rad[i]
            r = _radial(uvp[i], axis_point, axis)
            concave = _norm(r) > 1e-9 and _dot(out_n, r) < 0
            if kind == "cone":
                semi = half[i] if _dot(z, axis) >= 0 else -half[i]
                key = Key("cone", axis_point, axis, radius, semi, concave)
            else:
                key = Key("cylinder", axis_point, axis, radius, 0.0, concave)
        elif kind == "sphere":
            axis_point, radius = tuple(fo[i]), rad[i]
            axis = _canon(tuple(fa[i])) if not math.isnan(fa[i][0]) else (0.0, 0.0, 1.0)
            key = Key("sphere", axis_point, (), radius, 0.0, _dot(out_n, _sub(uvp[i], axis_point)) < 0)
        elif kind == "torus":
            z = tuple(fa[i])
            axis, axis_point, radius = _canon(z), tuple(fo[i]), rad[i]
            flat = _radial(uvp[i], axis_point, axis)
            concave = False
            if _norm(flat) > 1e-9:
                n = _norm(flat)
                ring = tuple(axis_point[k] + flat[k] / n * radius for k in range(3))
                concave = _dot(out_n, _sub(uvp[i], ring)) < 0
            key = Key("torus", axis_point, axis, radius, rad2[i], concave)
        elif rec is not None and rec["face_kind"][i] == 2:
            kind, axis, axis_point, radius = "cylinder", rec["face_dir"][i], rec["face_origin"][i], rec["face_radius"][i]
            key = Key("cylinder", axis_point, axis, radius, 0.0, rec["face_concave"][i])
        elif rec is not None and rec["face_kind"][i] == 1:
            kind, normal = "plane", rec["face_dir"][i]
            key = Key("plane", rec["face_origin"][i], normal)
        else:
            key = Key("other", c, ())
        fr = FaceRec(i, kind, normal, area[i], c, axis=axis, axis_point=axis_point, radius=radius, key=key)
        rev = fr.rev = ori[i] < 0
        for w in face_wires[i]:
            es, os_ = wire_edges[w], wire_or[w]
            lp = [(e, o > 0) for e, o in zip(es, os_)]
            if rev:
                # the records keep a reversed face's loops in its surface's sense
                lp = [(e, not f) for e, f in reversed(lp)]
            fr.edges.extend(e for e, _ in lp)
            fr.loops.append(lp)
        faces.append(fr)

    length = ec["length"].tolist()
    mid = ec["mid"].tolist()
    ax = ec["axis"].tolist()
    ctr = ec["center"].tolist()
    erad = ec["radius"].tolist()
    seam = ec["is_seam"].tolist()
    edge_faces = _rows(adj["edge_faces"])
    edge_verts = _rows(adj["edge_vertices"])
    edges = []
    for j in range(ne):
        vs = edge_verts[j]
        er = EdgeRec(j, "other", length[j], tuple(mid[j]), sorted(set(edge_faces[j])), (vs[0], vs[1]))
        er.seam = bool(seam[j])
        k = ck[j]
        rk = rec["edge_kind"][j] if rec is not None else 0
        if k == 1:
            er.kind = "line"
            er.direction = tuple(ax[j])
        elif k == 2 or rk == 2:
            er.d = 2 * (erad[j] if k == 2 else rec["edge_radius"][j])
            er.circle_center = tuple(ctr[j]) if k == 2 else rec["edge_center"][j]
            er.kind = "circle" if vs[0] == vs[1] else "arc"
        elif k == 3 or rk == 3:
            er.kind = "ellipse"
        elif rk == 1:
            er.kind = "line"
            er.direction = rec["edge_dir"][j]
        else:
            er.kind = "bspline"
        edges.append(er)
    return faces, edges, verts


class KBody:
    """A kernel body of the fork (see the module docstring): a native shape handle and what the topology layer
    caches on it. ``_names`` ... ``_rho`` ride along unchanged (persistence keeps them)."""

    __slots__ = ("_ks", "_names", "_pname", "_material", "_color", "_anchors", "_cache", "_joints", "_meta",
                 "_rho")

    def __init__(self, body: Any, names: Any = None, name: Optional[str] = None, material: Optional[str] = None,
                 color: Optional[str] = None, anchors: Optional[dict] = None, joints: Optional[dict] = None,
                 meta: Optional[dict] = None, rho: Optional[float] = None) -> None:
        if not is_native(body):
            raise TypeError(f"a fork body holds an ICadKernel shape handle, not {type(body).__name__}")
        self._ks = body
        self._names = list(names or [])
        self._pname, self._material, self._color = name, material, color
        self._anchors = dict(anchors or {})
        self._joints = dict(joints or {})
        self._meta = dict(meta or {})
        self._rho = rho
        self._cache: dict = {}
        from . import _kgeom  # pylint: disable=import-outside-toplevel

        lin = _kgeom.take_lineage(body)
        if lin is not None:
            self._cache["b3d_lineage"] = lin

    @property
    def _shape(self) -> Any:
        return self._ks

    def shells(self) -> list:
        """The connected groups of faces (by shared edges): each closed group as a body of this kind, each open
        one as a Sheet (each group's faces kept, sewn by the kernel)"""
        faces = self._faces
        if not faces:
            return []
        adj: dict = {fr.index: set() for fr in faces}
        for e in self._edges:
            for a in e.faces:
                for b in e.faces:
                    if a != b:
                        adj[a].add(b)
        seen: set = set()
        groups: list = []
        for fr in faces:
            if fr.index in seen:
                continue
            stack, grp = [fr.index], []
            while stack:
                i = stack.pop()
                if i in seen:
                    continue
                seen.add(i)
                grp.append(i)
                stack.extend(adj[i] - seen)
            groups.append(grp)
        if len(groups) == 1:
            return [self]
        k = kernel()
        out = []
        for grp in groups:
            others = [i for i in adj if i not in grp]
            body, closed = k.sew([k.remove_faces(self._shape, others)], 1e-6)
            out.append(self._derive(body) if closed else Sheet(body))
        return out

    def _derive(self, body: Any, names: Any = None) -> "KBody":
        return type(self)(body, self._names if names is None else names, self._pname, self._material, self._color,
                          self._anchors, self._joints, self._meta, self._rho)

    # ---------------------------------------------------------------- topology
    def _topo(self):
        cache = self._cache
        if "topo" not in cache:
            faces, edges, verts = records(self._shape, cache)
            cache["topo"] = (faces, edges)
            cache["verts"] = verts
            cache["fprops"] = cache["eprops"] = True
        return cache["topo"]

    @property
    def _faces(self) -> list:
        return self._topo()[0]

    @property
    def _edges(self) -> list:
        return self._topo()[1]

    def _loops(self) -> list:
        return [f.loops for f in self._faces]

    def vertices(self) -> list:
        self._topo()
        return list(self._cache["verts"])

    def _fill_face_props(self, faces) -> None:
        pass

    def _face_props(self) -> None:
        self._topo()

    def _edge_props(self) -> None:
        self._topo()

    def _edge_curve_data(self):
        cache = self._cache
        if "ecurves" not in cache:
            cache["ecurves"] = _native.edge_pieces_exact(kernel(), self._shape)
        return cache["ecurves"]

    # ---------------------------------------------------------------- queries
    def _kmass(self):
        cache = self._cache
        m = cache.get("kmass")
        if m is None:
            m = cache["kmass"] = self._shape.mass_properties()
        return m

    @property
    def volume(self) -> float:
        if "volume" not in self._cache:
            self._cache["volume"] = float(self._kmass()["volume"])
        return self._cache["volume"]

    def _mass(self):
        if "mass" not in self._cache:
            m = self._kmass()
            self._cache["mass"] = (float(m["area"]), float(m["volume"]), tuple(m["centroid"].tolist()))
        return self._cache["mass"]

    @property
    def area(self) -> float:
        return self._mass()[0]

    @property
    def center_of_mass(self) -> tuple:
        return self._mass()[2]

    def _density(self) -> Optional[float]:
        if "mass_g" in self._meta:
            v = self.volume
            return float(self._meta["mass_g"]) / v if v > 0 else None
        if "density" in self._meta:
            return float(self._meta["density"]) * 1e-3
        return self._rho

    @property
    def inertia(self):
        t = self._kmass()["inertia"].tolist()
        rho = self._density()
        return [[v * (1.0 if rho is None else rho) for v in row] for row in t]

    @property
    def bbox(self) -> BBox:
        if "bbox" not in self._cache:
            mn, mx = self._shape.bbox()
            self._cache["bbox"] = BBox(mn, mx)
        return self._cache["bbox"]

    def mesh(self, *, tolerance: float = 0.01):
        m = self._shape.tessellate(float(tolerance))
        return [tuple(p) for p in m["positions"].tolist()], [tuple(t) for t in m["triangles"].tolist()]

    def __copy__(self):
        return self._derive(self._shape)

    def __deepcopy__(self, memo):
        return self._derive(self._shape)

    def __reduce__(self):
        return (_unpickle, (type(self), bytes(self._shape.native_encode()), self._names, self._pname,
                            self._material, self._color, self._anchors, self._joints, self._meta, self._rho))

    def __repr__(self) -> str:
        return f"<{type(self).__name__}>"


def _unpickle(cls, data, names, pname, material, color, anchors, joints, meta=None, rho=None):
    return cls(kernel().native_decode(data), names, pname, material, color, anchors, joints, meta, rho)


class Part(KBody):
    """A solid body of the fork (see the module docstring)."""

    __slots__ = ()

    def solids(self) -> list:
        return solids(self)


class Sheet(Part):
    """An open-faced body of the fork (one or more faces that enclose nothing)."""

    __slots__ = ()

    @property
    def volume(self) -> float:  # type: ignore[override]
        return 0.0

    def solids(self) -> list:  # type: ignore[override]
        return []


def handle(P: Any) -> Any:
    """The handle a fork body holds: what re-wrapping it in another body object takes."""
    return P._ks


def body_id(P: Any) -> int:
    """A stable identity of the geometry behind a fork body (shared by re-wraps of the same handle), never
    given to another handle: records kept by it (plane frames, face orders) outlive the handle, and id() would
    hand a dead handle's record to a new one."""
    return P._ks.serial


def wrap(h: Any) -> Any:
    """A fork body for a handle: a Part when it holds a solid, else a Sheet."""
    return Part(h) if h.counts()["solids"] > 0 else Sheet(h)


class Mesh:
    """A tessellation: positions [(x, y, z)], triangles [(a, b, c)], the face of each triangle."""

    __slots__ = ("positions", "triangles", "tri_face")

    def __init__(self, m: Any) -> None:
        self.positions = [tuple(p) for p in m["positions"].tolist()]
        self.triangles = [tuple(t) for t in m["triangles"].tolist()]
        self.tri_face = m["tri_face"]


def mesh(P: Any, chord: float) -> Mesh:
    """The body's tessellation (ICadKernel), cached per chord on the body."""
    key = ("b3d_kmesh", float(chord))
    hit = P._cache.get(key)
    if hit is None:
        hit = P._cache[key] = Mesh(P._shape.tessellate(float(chord)))
    return hit


def massprops(P: Any):
    """mechfaber_cad_kernel.types.MassProps (volume, area, centroid, inertia about the centroid) of a body."""
    from mechfaber_cad_kernel.types import MassProps

    m = P._kmass()
    return MassProps(float(m["volume"]), float(m["area"]), tuple(m["centroid"].tolist()),
                     tuple(tuple(r) for r in m["inertia"].tolist()))


def classify(P: Any, p) -> str:
    """"inside" / "outside" / "boundary" of a point against a body (ICadKernel)."""
    return ("outside", "inside", "boundary")[int(P._shape.classify([tuple(p)])[0])]


def solids(P: Any) -> list:
    """The separate solids of a body as the kernel holds them: each region of material with all its shells (an
    inner void stays in the solid around it; pieces touching only along an edge or at a point are separate),
    each made by removing the other faces and sewing what is left closed (ICadKernel)."""
    cache = P._cache
    hit = cache.get("solid_parts")
    if hit is not None:
        return list(hit)
    P._topo()
    adj = ktopo(P)["adjacency"]
    shell_faces = _rows(adj["shell_faces"])
    regions = [sorted({f for s in shells for f in shell_faces[s]}) for shells in _rows(adj["solid_shells"])]
    k = kernel()
    nf = len(P._faces)
    lin = cache.get("b3d_lineage")  # an operation's lineage, carried on to each solid
    out = []
    for keep in regions:
        ks = set(keep)
        others = [i for i in range(nf) if i not in ks]
        if lin is None:
            sheet = k.remove_faces(P._shape, others) if others else P._shape
            body, closed = k.sew([sheet], 1e-6)
        else:
            r = lin[0]
            if others:
                r = r.then(k.remove_faces(P._shape, others, lineage=True))
            sewn, closed = k.sew([r.shape], 1e-6, lineage=True)
            r = r.then(sewn)
            body = r.shape
        if not closed:
            # a solid region of the kernel's own body that does not close again: an error, never material
            # that silently disappears from the result
            from mechfaber_cad_kernel.errors import KernelError

            raise KernelError("NotSolid", f"solids: region {len(out)} of the body does not sew closed")
        out.append(P._derive(body))
        if lin is not None:
            out[-1]._cache["b3d_lineage"] = (r, lin[1])
            if "b3d_operand_locs" in cache:
                out[-1]._cache["b3d_operand_locs"] = cache["b3d_operand_locs"]
    cache["solid_parts"] = out
    return list(out)

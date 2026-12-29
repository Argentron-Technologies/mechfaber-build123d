"""Neutral data types of the SPI.

All flat and C-lowerable: tuples, floats, ints, strings and lists of them. NamedTuples (immutable, cheap to
build: topology is built for every part a script queries, so construction cost matters).

Conventions fixed by the SPI: millimetres, radians, right-handed axes, 4x4 row-vector matrices
(p' = p . A + t, the translation in the last row), outward normals, solid faces facing out.

Curves cross the boundary as ``(kind, data)`` tuples:
    ("line",  [x0, y0, z0, x1, y1, z1])
    ("arc",   [cx, cy, cz, ax, ay, az, xx, xy, xz, r, start, end])   centre, axis, x direction, radius, angles
    ("nurbs", [degree, n, *points4 (x, y, z, w) * n, *knots])
2D profile segments (on a Frame2) as
    ("line", [x0, y0, x1, y1])
    ("arc",  [cx, cy, r, start, sweep])
"""
from __future__ import annotations

from typing import Any, NamedTuple, Optional, Sequence, Union

Vec3 = tuple[float, float, float]
Mat4 = Sequence[Sequence[float]]                  # 4x4, row-vector convention
Frame2 = tuple[Vec3, Vec3, Vec3]                  # (origin, x direction, y direction) of a 2D profile's plane
Curve = tuple[str, Any]                           # ("line" | "arc" | "nurbs", data): see the module docstring
Seg2 = tuple[str, Any]                            # ("line" | "arc", data) in a Frame2
Grid = Any                                        # rows of points: list[list[Vec3]] or homogeneous list[list[(x, y, z, w)]]


# ---------------------------------------------------------------------------- surfaces of faces

class Plane(NamedTuple):
    origin: Vec3
    normal: Vec3                                  # the surface's own normal (u x v); FaceInfo.sense says if outward


class Cylinder(NamedTuple):
    origin: Vec3                                  # a point on the axis
    axis: Vec3                                    # the surface frame's z (x x y), as the kernel holds it
    x_axis: Vec3
    radius: float


class Cone(NamedTuple):
    origin: Vec3
    axis: Vec3
    x_axis: Vec3
    radius: float                                 # radius at origin
    semi_angle: float                             # radians, signed along axis


class Sphere(NamedTuple):
    centre: Vec3
    axis: Optional[Vec3]                          # the frame's z when the kernel has a frame
    x_axis: Optional[Vec3]
    radius: float


class Torus(NamedTuple):
    origin: Vec3
    axis: Vec3
    x_axis: Vec3
    major: float
    minor: float


class NurbsSurface(NamedTuple):
    rational: bool
    points: Optional[Grid]                        # polynomial control grid (rows of Vec3), or None
    homogeneous: Optional[Grid]                   # rational control grid (rows of (xw, yw, zw, w)), or None
    u_knots: Sequence[float]
    v_knots: Sequence[float]


class OtherSurface(NamedTuple):                   # offset / swept surfaces the adapter cannot express
    pass


Surface = Union[Plane, Cylinder, Cone, Sphere, Torus, NurbsSurface, OtherSurface]


# ---------------------------------------------------------------------------- curves of edges

class LineCurve(NamedTuple):
    start: Vec3
    end: Vec3


class CircleCurve(NamedTuple):
    centre: Vec3
    axis: Vec3
    x_axis: Vec3
    radius: float


class EllipseCurve(NamedTuple):
    centre: Vec3


class NurbsCurve(NamedTuple):
    rational: bool
    points: Optional[Sequence[Sequence[float]]]        # polynomial control points, or None
    homogeneous: Optional[Sequence[Sequence[float]]]   # rational control points (xw, yw, zw, w), or None
    knots: Sequence[float]


class OtherCurve(NamedTuple):
    pass


EdgeCurve = Union[LineCurve, CircleCurve, EllipseCurve, NurbsCurve, OtherCurve]


# ---------------------------------------------------------------------------- topology

class FaceInfo(NamedTuple):
    surface: Surface
    sense: bool                                   # outward normal = the surface's own normal
    loops: tuple[tuple[tuple[int, bool], ...], ...]   # (edge, forward) per loop, outer first
    param: Optional[NurbsSurface]                 # the face's own NURBS parameterisation, when the kernel has one
    domain: Optional[tuple[tuple[float, float], tuple[float, float]]]   # ((u0, u1), (v0, v1)) of param


class EdgeInfo(NamedTuple):
    curve: EdgeCurve
    vertices: tuple[int, int]
    faces: tuple[int, ...]                        # the faces using the edge, one entry per use
    seam: bool                                    # both uses are the same face


class Region(NamedTuple):
    shells: tuple[int, ...]
    void: bool


class Topology(NamedTuple):
    """Faces, edges and vertices of one shape. Indices are local to this value: feature calls take indices
    from kernel.topology(shape) of the same shape and nothing else may depend on them."""
    faces: tuple[FaceInfo, ...]
    edges: tuple[EdgeInfo, ...]
    vertices: tuple[Vec3, ...]
    shells: tuple[tuple[tuple[int, bool], ...], ...]   # (face, forward) per shell
    regions: tuple[Region, ...]                   # material regions and voids (the space outside not listed)


# ---------------------------------------------------------------------------- queries

class MassProps(NamedTuple):
    volume: float
    area: float
    centroid: Vec3
    inertia: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


class BBox(NamedTuple):
    min: Vec3
    max: Vec3


class RayHit(NamedTuple):
    face: int
    point: Vec3
    t: float


class Distance(NamedTuple):
    verdict: str                                  # "yes" | "no" | "undecided"
    lower: float
    upper: float
    points: Optional[tuple[Vec3, Vec3]]


PointClass = str                                  # "inside" | "outside" | "boundary"


class Mesh(NamedTuple):
    positions: list[Vec3]
    triangles: list[tuple[int, int, int]]


# ---------------------------------------------------------------------------- hidden lines

class DrawPiece(NamedTuple):
    visible: bool
    covered: bool
    geometry: tuple[Any, ...]                     # 2D segments: {"Line": {a, b}} | {"Arc": {center, radius,
                                                  # start, sweep}} | {"Cubic": {p0..p3}} | {"Conic": {a, apex, b, w}}


class DrawLine(NamedTuple):
    kind: str                                     # "edge" | "silhouette"
    edge: Optional[int]                           # the edge (topology index of its shape) for kind "edge"
    tangent: bool                                 # an edge between tangent faces
    placement: int                                # which of the shapes passed in
    pieces: tuple[DrawPiece, ...]


class Drawing(NamedTuple):
    lines: tuple[DrawLine, ...]
    unsupported: tuple[Any, ...] = ()           # what the kernel could not draw (empty when complete)


# ---------------------------------------------------------------------------- exchange

class StepProduct(NamedTuple):
    instance: str                                 # the instance name under the assembly
    name: Optional[str]                           # the product name (None: leave the writer's)
    shape: Any
    colour: Optional[tuple[float, float, float]]  # rgb 0..1


class StepProducts(NamedTuple):
    """The product structure write_step gives the shapes: one product per part under an assembly (or a single
    part when assembly is None), with names and colours."""
    assembly: Optional[str]
    parts: list[StepProduct]


class StepBody(NamedTuple):
    name: str
    shape: Any
    item: Optional[int]                           # the file's entity id of the solid item, when known


class StepRead(NamedTuple):
    bodies: list[StepBody]
    failures: list[str]


NATIVE_MAGIC = b"CADKNB1\n"


class NativeBytes(NamedTuple):
    """A shape in a kernel's native format, tagged: native_decode refuses another kernel's bytes.
    Serialised as NATIVE_MAGIC, a 4-byte little-endian header length, "<kernel_id>\\n<kernel_version>\\n", payload."""
    kernel_id: str
    kernel_version: str
    payload: bytes

    def to_bytes(self) -> bytes:
        head = f"{self.kernel_id}\n{self.kernel_version}\n".encode()
        return NATIVE_MAGIC + len(head).to_bytes(4, "little") + head + bytes(self.payload)

    @classmethod
    def from_bytes(cls, data: bytes) -> "NativeBytes | None":
        """The tagged value, or None for untagged bytes (a raw native file written before tagging)."""
        m = len(NATIVE_MAGIC)
        if not data.startswith(NATIVE_MAGIC):
            return None
        n = int.from_bytes(data[m:m + 4], "little")
        head = data[m + 4:m + 4 + n].decode().split("\n")
        return cls(head[0], head[1], bytes(data[m + 4 + n:]))


# ---------------------------------------------------------------------------- operation inputs

class SurfaceSpec:
    """Inputs of Kernel.surface(): one of the NamedTuples below."""


class Ruled(NamedTuple):
    a: Curve
    b: Curve


class Fill(NamedTuple):
    boundary: list[Curve]


class Network(NamedTuple):
    us: list[Curve]
    vs: list[Curve]


class GridSurface(NamedTuple):
    points: list[Vec3]                            # row-major
    rows: int
    cols: int
    interpolate: bool                             # through the points (else they are control points)


class RationalGrid(NamedTuple):
    points: list[Vec3]
    weights: list[float]
    rows: int
    cols: int
    u_degree: int
    v_degree: int


SURFACE_KINDS = (Ruled, Fill, Network, GridSurface, RationalGrid)


class SweepLaws(NamedTuple):
    twist: float = 0.0                            # radians over the path
    end_scale: float = 1.0
    rails: Sequence[Curve] = ()
    orientation: str = "perpendicular"
    direction: Optional[Vec3] = None

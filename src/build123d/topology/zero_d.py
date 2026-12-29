"""
build123d topology

name: zero_d.py
by:   Gumyr (upstream); faber backend rewrite of the kernel-facing parts

desc:
    Vertex: a point, held as a VertexNode.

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

import itertools
from collections.abc import Iterable

from build123d._knodes import VertexNode
from build123d.build_enums import Keep, Select, Unit
from build123d.geometry import Axis, Location, Matrix, Plane, Vector, VectorLike

from .shape_core import _CLS, Shape, ShapeList


class Vertex(Shape[VertexNode]):
    """A single point in space"""

    order = 0.0
    build123d_type = "Vertex"

    def __init__(self, *args, **kwargs):
        if not args and not kwargs:
            super().__init__(None)
            return
        node = kwargs.pop("ocp_vx", None)
        v = kwargs.pop("v", None)
        x = kwargs.pop("X", 0)
        y = kwargs.pop("Y", 0)
        z = kwargs.pop("Z", 0)
        if kwargs:
            raise ValueError(f"Unexpected argument(s): {', '.join(kwargs.keys())}")
        if args:
            if isinstance(args[0], VertexNode):
                node = args[0]
            elif hasattr(args[0], "kind") and not isinstance(args[0], Iterable):
                node = args[0]
            elif isinstance(args[0], Iterable):
                v = args[0]
            else:
                x, y, z = tuple(args[:3]) + (0,) * (3 - len(args))
        if v is not None:
            x, y, z = itertools.islice(itertools.chain(v, [0, 0, 0]), 3)
        if node is None:
            node = VertexNode((float(x), float(y), float(z)))
        super().__init__(node)

    @property
    def _dim(self) -> int:
        return 0

    @property
    def volume(self) -> float:
        return 0.0

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        return 0.0

    @property
    def _point(self) -> tuple[float, float, float]:
        """The point, including the current Location"""
        self._needs_geometry("position")
        return self.wrapped.p

    @property
    def X(self) -> float:
        """The X coordinate of this Vertex, including its current Location."""
        return self._point[0]

    @property
    def Y(self) -> float:
        """The Y coordinate of this Vertex, including its current Location."""
        return self._point[1]

    @property
    def Z(self) -> float:
        """The Z coordinate of this Vertex, including its current Location."""
        return self._point[2]

    @classmethod
    def extrude(cls, obj: Shape, direction: VectorLike) -> Vertex:
        raise NotImplementedError("Vertices can't be created by extrusion")

    def __add__(self, other) -> Vertex:  # type: ignore
        if isinstance(other, Vertex):
            return Vertex(self.X + other.X, self.Y + other.Y, self.Z + other.Z)
        if isinstance(other, (Vector, tuple)):
            o = Vector(other)
            return Vertex(self.X + o.X, self.Y + o.Y, self.Z + o.Z)
        raise TypeError(
            "Vertex addition only supports Vertex,Vector or tuple(float,float,float) as input"
        )

    def __sub__(self, other) -> Vertex:  # type: ignore
        if isinstance(other, Vertex):
            return Vertex(self.X - other.X, self.Y - other.Y, self.Z - other.Z)
        if isinstance(other, (Vector, tuple)):
            o = Vector(other)
            return Vertex(self.X - o.X, self.Y - o.Y, self.Z - o.Z)
        raise TypeError(
            "Vertex subtraction only supports Vertex,Vector or tuple(float,float,float)"
        )

    def __and__(self, *args, **kwargs):
        raise NotImplementedError("Vertices can't be intersected")

    def _intersect(self, other, tolerance: float = 1e-6, include_touched: bool = False):
        """Single-object intersection for Vertex: the vertex, if it lies on / in the other shape"""
        if isinstance(other, Vector):
            other = Vertex(other)
        elif isinstance(other, Location):
            other = Vertex(other.position)
        elif isinstance(other, Axis):
            return ShapeList([self]) if other.intersect(self.center()) else None
        elif isinstance(other, Plane):
            return ShapeList([self]) if other.contains(self.center(), tolerance) else None
        if isinstance(other, Vertex):
            return ShapeList([self]) if self.distance_to(other) <= tolerance else None
        return other._intersect(self, tolerance, include_touched)

    def __iter__(self):
        return iter((self.X, self.Y, self.Z))

    def __repr__(self) -> str:
        if self.is_empty:
            return "Vertex()"
        return f"Vertex({self.X}, {self.Y}, {self.Z})"

    def center(self) -> Vector:
        """The center of a vertex is itself!"""
        self._needs_geometry("center")
        return Vector(self)

    def split(self, tool, keep: Keep = Keep.TOP):
        raise NotImplementedError("Vertices cannot be split.")

    def to_tuple(self) -> tuple[float, float, float]:
        return self._point

    def transform_shape(self, t_matrix: Matrix) -> Vertex:
        """A copy of this Vertex transformed by the matrix"""
        return Vertex(*t_matrix.multiply(Vector(self)))

    def vertex(self) -> Vertex:
        return self

    def vertices(self, select: Select = Select.ALL) -> ShapeList[Vertex]:
        """vertices - all the vertices in this Shape"""
        found = ShapeList() if self.is_empty else ShapeList((self,))
        return self._select(found, select)


def topo_explore_common_vertex(edge1, edge2) -> Vertex:
    """Given two edges, find the common vertex (the same sub-shape); the empty Vertex if there is none"""
    from . import _topods
    from .shape_core import _topods_entities

    node1 = edge1 if not isinstance(edge1, Shape) else edge1.wrapped
    node2 = edge2 if not isinstance(edge2, Shape) else edge2.wrapped
    # edges of one body share their corners; an edge of a body and one made apart from it share none
    src1, src2 = getattr(node1, "src", None), getattr(node2, "src", None)
    if (src1 is None) != (src2 is None) or (
        src1 is not None and _topods.body_token(src1[0]) is not _topods.body_token(src2[0])
    ):
        return Vertex()
    for v1 in _topods_entities(node1, "vertex"):
        for v2 in _topods_entities(node2, "vertex"):
            if _topods.is_same(v1, v2):
                return Vertex(v1)
    return Vertex()


_CLS["Vertex"] = Vertex


def __getattr__(name: str):
    """Upstream helpers the faber backend has not ported: importable, refused when used"""
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _bridge

    return _bridge.missing(f"{__name__}.{name}")

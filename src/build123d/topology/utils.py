"""
build123d topology

name: utils.py
by:   Gumyr
date: January 07, 2025

desc:

This module provides utility functions and helper classes for the build123d CAD library, enabling
advanced geometric operations and facilitating the use of the OpenCascade CAD kernel. It complements
the core library by offering reusable and modular tools for manipulating shapes, performing Boolean
operations, and validating geometry.

Key Features:
- **Geometric Utilities**:
  - `polar`: Converts polar coordinates to Cartesian.
  - `tuplify`: Normalizes inputs into consistent tuples.
  - `find_max_dimension`: Computes the maximum bounding dimension of shapes.

- **Shape Creation**:
  - `_make_loft`: Creates lofted shapes from wires and vertices.
  - `_make_topods_face_from_wires`: Generates planar faces with optional holes.

- **Boolean Operations**:
  - `new_edges`: Identifies newly created edges from combined shapes.

- **Enhanced Math**:
  - `isclose_b`: Overrides `math.isclose` with a stricter absolute tolerance.

This module is a critical component of build123d, supporting complex CAD workflows and geometric
transformations while maintaining a clean, extensible API.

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

from collections.abc import Iterable
from math import cos, isclose, radians, sin
from typing import TYPE_CHECKING, Any

from build123d.geometry import TOLERANCE, BoundBox, Vector, VectorLike

from build123d._knodes import CompoundNode

from .shape_core import Shape, ShapeList

if TYPE_CHECKING:  # pragma: no cover
    from .one_d import Edge


def delta(shapes_one: Iterable[Shape], shapes_two: Iterable[Shape]) -> list[Shape]:
    """Compare the OCCT objects of each list and return the differences"""
    shapes_one = list(shapes_one)
    shapes_two = list(shapes_two)
    one = set(shapes_one)
    two = set(shapes_two)
    return [s for s in shapes_one if s not in two] + [s for s in shapes_two if s not in one]


def find_max_dimension(shapes: Shape | Iterable[Shape]) -> float:
    """Return the maximum dimension of one or more shapes"""
    shapes = shapes if isinstance(shapes, Iterable) else [shapes]
    shapes = list(shapes)
    bbox = shapes[0].bounding_box()
    for s in shapes[1:]:
        bbox = bbox.add(s.bounding_box())
    return bbox.diagonal


def isclose_b(x: float, y: float, rel_tol=1e-9, abs_tol=1e-14) -> bool:
    """Determine whether two floating point numbers are close in value.
    Overridden abs_tol default for the math.isclose function.

    Args:
        x (float): First value to compare
        y (float): Second value to compare
        rel_tol (float, optional): Maximum difference for being considered "close",
            relative to the magnitude of the input values. Defaults to 1e-9.
        abs_tol (float, optional): Maximum difference for being considered "close",
            regardless of the magnitude of the input values. Defaults to 1e-14
            (unlike math.isclose which defaults to zero).

    Returns: True if a is close in value to b, and False otherwise.
    """
    return isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol)


def new_edges(*objects: Shape, combined: Shape) -> ShapeList[Edge]:
    """new_edges

    Given a sequence of shapes and the combination of those shapes, find the newly added edges:
    the parts of the combination's edges that lie on none of the objects' edges

    Args:
        objects (Shape): sequence of shapes
        combined (Shape): result of the combination of objects

    Returns:
        ShapeList[Edge]: new edges
    """
    from .one_d import Edge
    from ._intersect import clip_edges

    originals = [e.wrapped for obj in objects for e in obj.edges() if not e.is_empty]
    edges = []
    for edge in combined.edges():
        if edge.is_empty:
            continue
        node = edge.wrapped
        pieces = clip_edges(node, originals, "outside") if originals else [node]
        for piece in pieces:
            whole = len(pieces) == 1 and tuple(piece.pieces) == tuple(node.pieces)
            found = edge if (piece is node or whole) else Edge(piece)
            found.topo_parent = combined
            edges.append(found)
    return ShapeList(edges)


def _make_topods_face_from_wires(outer_wire, inner_wires=None):
    """_make_topods_face_from_wires

    Makes a planar face node from one or more wire nodes

    Raises:
        ValueError: outer wire not closed
        ValueError: wires not planar
        ValueError: inner wire not closed
        ValueError: internal error
    """
    from . import _bridge as kb_

    def closed(w) -> bool:
        edges = list(w.edges) if w.kind == "wire" else [w]
        a = kb_.curve(edges[0]).start
        b = kb_.curve(edges[-1]).end
        return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5 < 1e-6 or kb_.curve(edges[0]).closed

    if inner_wires and not closed(outer_wire):
        raise ValueError("Cannot build face(s): outer wire is not closed")
    inner_wires = list(inner_wires) if inner_wires else []
    for inner_wire in inner_wires:
        if not closed(inner_wire):
            raise ValueError("Cannot build face(s): inner wire is not closed")
    edges = lambda w: list(w.edges) if w.kind == "wire" else [w]
    try:
        from ._bridge_curves import shared_plane

        outer = edges(outer_wire)
        return kb_.make_face(outer, [edges(w) for w in inner_wires], shared_plane(outer))
    except (kb_.BackendError, kb_.KernelError) as e:
        if "planar" in str(e):
            raise ValueError("Cannot build face(s): wires not planar") from None
        raise ValueError(f"Cannot build face(s): {e}") from None


def unwrapped_shapetype(obj: Shape) -> str:
    """The node kind of a shape ('vertex' ... 'compound', upstream's TopAbs_ShapeEnum), looking through a
    compound whose members are all of one kind"""
    if isinstance(obj.wrapped, CompoundNode):
        kinds = {o.wrapped.kind for o in obj}
        return kinds.pop() if len(kinds) == 1 else "compound"
    return obj.wrapped.kind


def polar(length: float, angle: float) -> tuple[float, float]:
    """Convert polar coordinates into cartesian coordinates"""
    return (length * cos(radians(angle)), length * sin(radians(angle)))


def tuplify(obj: Any, dim: int) -> tuple | None:
    """Create a size tuple"""
    if obj is None:
        result = None
    elif isinstance(obj, (tuple, list)):
        result = tuple(obj)
    else:
        result = tuple([obj] * dim)
    return result


def __getattr__(name: str):
    """Upstream helpers the faber backend has not ported: importable, refused when used"""
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _bridge

    return _bridge.missing(f"{__name__}.{name}")

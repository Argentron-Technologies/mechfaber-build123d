"""
build123d topology

name: shape_core.py
by:   Gumyr (upstream); faber backend rewrite of the kernel-facing parts

desc:
    The Shape base class, ShapeList, GroupBy and Joint.

    In the faber backend, ``Shape.wrapped`` holds a node (build123d._knodes) whose geometry belongs to the
    active kernel, reached through ICadKernel (topology/_bridge.py). ShapeList,
    GroupBy and Joint are upstream build123d code, with OCCT calls replaced by Shape methods.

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
from enum import Enum
import itertools
import math
import warnings
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import reduce
from math import inf
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    NoReturn,
    Protocol,
    SupportsIndex,
    Union,
)
from typing import cast as tcast
from typing import overload

import numpy as np
from anytree import NodeMixin, RenderTree
from IPython.lib.pretty import RepresentationPrinter, pretty
from typing_extensions import Self, TypeVar, deprecated

from bd_materials import FinishedMaterial, resolve as resolve_material

from build123d._gp import TopLoc_Location, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec, gp_XYZ
from build123d._knodes import (
    EMPTY,
    CompoundNode,
    EdgeNode,
    FaceNode,
    Node,
    ShellNode,
    SolidNode,
    VertexNode,
    WireNode,
    leaves,
)
from build123d.build_constants import UNITS_PER_KILOGRAM, UNITS_PER_METER
from build123d.build_enums import (
    CenterOf,
    Convexity,
    GeomType,
    Keep,
    Select,
    SortBy,
    Transition,
    Unit,
)
from build123d.geometry import (
    DEG2RAD,
    TOLERANCE,
    Axis,
    BoundBox,
    Color,
    ColorLike,
    Location,
    Matrix,
    OrientedBoundBox,
    Plane,
    Vector,
    VectorLike,
    apply_location_like,
    logger,
)

from . import _bridge as kb_
from . import _booleans, _distance, _mass, _order, _topods
from .history import ShapeHistory

if TYPE_CHECKING:  # pragma: no cover
    from .zero_d import Vertex  # pylint: disable=R0801
    from .one_d import Edge, Wire  # pylint: disable=R0801
    from .two_d import Face, Shell  # pylint: disable=R0801
    from .three_d import Solid  # pylint: disable=R0801
    from .composite import Compound  # pylint: disable=R0801
    from build123d.build_part import BuildPart  # pylint: disable=R0801
    from build123d.build_sheet import BuildSheet  # pylint: disable=R0801

# isinstance checks in the upstream ShapeList code below read these as the node kinds
TopoDS_Shape = Node
TopoDS_Vertex = VertexNode
TopoDS_Edge = EdgeNode
TopoDS_Wire = WireNode
TopoDS_Face = FaceNode
TopoDS_Shell = ShellNode
TopoDS_Solid = SolidNode
TopoDS_Compound = CompoundNode
TOPODS = TypeVar("TOPODS", bound=Node)

Shapes = Literal["Vertex", "Edge", "Wire", "Face", "Shell", "Solid", "Compound"]

T = TypeVar("T", bound="Shape")
K = TypeVar("K")

# every concrete shape class registers itself here so the base class can make sub-shapes
_CLS: dict[str, type] = {}

_KIND_CLASS = {
    "vertex": "Vertex",
    "edge": "Edge",
    "wire": "Wire",
    "face": "Face",
    "shell": "Shell",
    "solid": "Solid",
    "compound": "Compound",
}


def _cls(name: str) -> type:
    return _CLS[name]


def downcast(obj: Node) -> Node:
    """Nodes are already their own kind (kept for API compatibility)"""
    return obj


def fix(obj: Node) -> Node:
    """Healing is the kernel's business: a node the kernel made is returned as it is"""
    return obj


def shapetype(obj: Node) -> str:
    """The kind of a node ('vertex' ... 'compound'), upstream's TopAbs_ShapeEnum"""
    if obj is None:
        raise ValueError("Null TopoDS_Shape object")
    return obj.kind


def unwrapped_shapetype(obj: Shape) -> str:
    """The kind of a shape, looking through a compound that holds one kind only"""
    if obj.is_empty:
        return "compound"
    if obj.wrapped.kind != "compound":
        return obj.wrapped.kind
    kinds = {leaf.kind for leaf in _leaves(obj.wrapped)}
    return kinds.pop() if len(kinds) == 1 else "compound"


_TOPODS_DIM = {"vertex": 0, "edge": 1, "wire": 1, "face": 2, "shell": 2, "solid": 3}


def topods_dim(obj: Node) -> int | None:
    """The dimension of a node; of a compound, its members' if they agree, else None"""
    if obj.kind != "compound":
        return _TOPODS_DIM[obj.kind]
    dims = {topods_dim(c) for c in obj.children}
    return dims.pop() if len(dims) == 1 else None


def _make_topods_compound_from_shapes(nodes: Iterable[Node | None]) -> CompoundNode:
    """A compound of the nodes (None entries left out)"""
    return CompoundNode([n for n in nodes if n is not None])


def _empty_compound_at(loc: gp_Trsf | None) -> CompoundNode:
    node = CompoundNode(())
    node.loc = None if loc is None or kb_.is_identity(loc) else gp_Trsf(loc)
    return node


def unwrap_topods_compound(compound: Node, fully: bool = True) -> Node:
    """Strip unnecessary compound wrappers (with fully=False one compound is left)"""
    if isinstance(compound, CompoundNode) and len(compound.children) == 1:
        single = compound.children[0]
        if isinstance(single, CompoundNode):
            return unwrap_topods_compound(single, fully)
        return single if fully else compound
    return compound


def get_top_level_topods_shapes(topods_shape: Node | None) -> list[Node]:
    """The non-compound shapes of a node, nested compounds looked through"""
    if topods_shape is None:
        return []
    if topods_shape.kind == "compound":
        return [n for c in topods_shape.children for n in get_top_level_topods_shapes(c)]
    return [topods_shape]


def _shape_of(node: Node) -> "Shape":
    """The build123d object for a node, of the class its kind names"""
    return _cls(_KIND_CLASS[node.kind])(node)


_leaves = leaves


def _curve_node(node: EdgeNode):
    from ._bridge_curves import as_curve_node  # pylint: disable=import-outside-toplevel

    return as_curve_node(node)


def _ends(node: EdgeNode) -> tuple:
    """(start, end, closed) of an edge as it runs (the kernel's values)"""
    a, b = _curve_node(node).ends()
    return a, b, math.dist(a, b) < 1e-6


def _edge_key(node: EdgeNode) -> tuple:
    c = _curve_node(node)
    m = c.point_at(0.5)
    a, b = c.ends()
    return ("e", round(c.length, 5)) + tuple(round(v, 5) for v in m) + tuple(
        sorted([tuple(round(v, 5) for v in a), tuple(round(v, 5) for v in b)])
    )


def _face_key(node: FaceNode) -> tuple:
    a, c = kb_.face_props(node)
    return ("f", round(a, 4)) + tuple(round(v, 4) for v in c)


def _geo_key(node: Node) -> tuple:
    """A key of a node's geometry (where it is, not which record it is)"""
    k = node.kind
    if k == "vertex":
        return ("v",) + tuple(round(v, 6) for v in node.p)
    if k == "edge":
        return _edge_key(node)
    if k == "face":
        return _face_key(node)
    if k == "wire":
        return ("w",) + tuple(sorted(_edge_key(e) for e in node.edges))
    if k in ("solid", "shell"):
        b = kb_.node_bbox(node)
        return (k,) + tuple(round(v, 5) for p in b for v in p)
    return ("c", id(node))


_KIND_ORDER = ["compound", "compsolid", "solid", "shell", "face", "wire", "edge", "vertex"]


def _topods_entities(shape: Node, topo_type: Shapes | str) -> list[Node]:
    """The distinct sub-shapes of one kind, in the order a topological traversal meets them (OCCT's
    TopExp_Explorer order: members in order, each face's loops, each loop's edges, each edge's vertices)"""
    kind = topo_type.lower()
    out: list[Node] = []
    seen: set = set()
    leaves = _leaves(shape) if kind != "compound" else [shape]
    # free curves of a compound that meet end to end share the vertex there, as the joined / fused curves
    # of a BuildLine or a Curve do in OCCT
    curve_points: set = set() if kind == "vertex" and len(leaves) > 1 else None
    for leaf in leaves:
        for n in _nodes_of_kind(leaf, kind):
            key = _topods.identity_key(n)
            if key in seen:
                continue
            if curve_points is not None and leaf.kind in ("edge", "wire"):
                pk = tuple(round(v, 6) + 0.0 for v in n.p)
                if pk in curve_points:
                    continue
                curve_points.add(pk)
            seen.add(key)
            out.append(n)
    return out


class Shape(NodeMixin, Generic[TOPODS]):
    """Shape

    Base class for all CAD objects such as Edge, Face, Solid, etc.

    Args:
        obj (Node, optional): the backend node. Defaults to None (an empty shape).
        label (str, optional): Defaults to ''.
        color (ColorLike, optional): Defaults to None.
        parent (Compound, optional): assembly parent. Defaults to None.

    Attributes:
        wrapped (Node): the backend node (geometry in the active kernel)
        label (str): user assigned label
        color (Color): object color
        joints (dict[str:Joint]): dictionary of joints bound to this object (Solid only)
        children (Shape): list of assembly children of this object (Compound only)
        topo_path (tuple[Shape, ...]): the shapes this one was extracted through,
            outermost first
        topo_parent (Shape): the outermost of those, where it came from
        topo_owner (Shape): the innermost of those, what it was taken out of
    """

    # pylint: disable=too-many-instance-attributes, too-many-public-methods

    build123d_type: ClassVar[str] = "Shape"
    composite_factories: ClassVar[dict[int | None, Callable]] = {}
    # keyed by node kind, upstream's TopAbs_ShapeEnum
    shape_constructors: ClassVar[dict[str, Callable]] = {}
    geometry_constructors: ClassVar[dict[type, Callable]] = {}

    shape_LUT = {
        "vertex": "Vertex",
        "edge": "Edge",
        "wire": "Wire",
        "face": "Face",
        "shell": "Shell",
        "solid": "Solid",
        "compound": "Compound",
        "compsolid": "CompSolid",
    }
    inverse_shape_LUT = {v: k for k, v in shape_LUT.items()}

    geom_LUT_FACE: dict = {}
    geom_LUT_EDGE: dict = {}

    _transModeDict = {
        Transition.TRANSFORMED: "transformed",
        Transition.ROUND: "round",
        Transition.RIGHT: "right",
    }

    _color: Color | None
    _material: FinishedMaterial | None

    class _DisplayNode(NodeMixin):
        """Used to create anytree structures from nodes"""

        def __init__(self, label="", address=None, position=None, parent=None):
            self.label = label
            self.address = address
            self.position = position
            self.parent = parent
            self.children = []

    _ordered_shapes = _KIND_ORDER

    order = 0.0

    # ---- Constructor ----

    def __init__(
        self,
        obj: Node | None = None,
        label: str = "",
        color: ColorLike | None = None,
        parent: Compound | None = None,
    ):
        if isinstance(obj, Shape):
            obj = obj.wrapped
        # A shape made from nothing is the zero of its class: an empty compound
        self._wrapped: Node = obj if obj is not None else CompoundNode(())
        self.for_construction = False
        self.label = label
        self.color = color
        self._material = None
        # parent must be set following children as post install accesses children
        self.parent = parent
        self.topo_path: tuple[Shape, ...] = ()
        self._history: ShapeHistory | None = None

    # ---- Properties ----

    @property
    def topo_parent(self) -> Shape | None:
        """The shape this one was ultimately taken out of."""
        return self.topo_path[0] if self.topo_path else None

    @topo_parent.setter
    def topo_parent(self, value: Shape | None) -> None:
        self.topo_path = () if value is None else (value,)

    @property
    def topo_owner(self) -> Shape | None:
        """The shape this one was taken directly out of."""
        return self.topo_path[-1] if self.topo_path else None

    def _extracted_from(self, source: Shape) -> None:
        self.topo_path = source.topo_path + (source,)

    @property
    def wrapped(self):
        """The backend node: the active kernel's geometry (not an OCCT shape)"""
        return self._wrapped

    @wrapped.setter
    def wrapped(self, shape: Node | None):
        if isinstance(shape, Shape):
            shape = shape.wrapped
        self._wrapped = shape if shape is not None else CompoundNode(())

    @property
    def is_empty(self) -> bool:
        """True for the zero of a shape class: a shape with nothing in it"""
        w = self._wrapped
        return isinstance(w, CompoundNode) and not w.children

    def __bool__(self):
        return not self.is_empty

    @classmethod
    def _zero_class(cls) -> type[Shape]:
        for base in cls.__mro__:
            if base.__name__ in Shape.inverse_shape_LUT or base.__name__ in (
                "Part",
                "Sketch",
                "Curve",
            ):
                return tcast(type[Shape], base)
        return Shape  # pragma: no cover

    @staticmethod
    def _zero_of(*shapes: Shape) -> Shape:
        classes = [shape._zero_class() for shape in shapes]
        return max(classes, key=lambda c: getattr(c, "order", 0.0))()

    def _needs_geometry(self, asked_for: str) -> None:
        if self.is_empty:
            raise ValueError(f"An empty {type(self).__name__} has no {asked_for}")

    @property
    @abstractmethod
    def _dim(self) -> int | None:
        """Dimension of the object"""

    @property
    def area(self) -> float:
        """area -the surface area of all faces in this Shape"""
        if self.is_empty:
            return 0.0
        return sum(kb_.face_props(f.wrapped)[0] for f in self.faces())

    @property
    def volume(self) -> float:
        """volume - the volume of this Shape (the sum over its solids)"""
        total = 0.0
        for leaf in _leaves(self._wrapped):
            if leaf.kind == "solid":
                total += leaf.body.volume
        return total

    @property
    def color(self) -> None | Color:
        """Get the shape's color.  If it's None, get the color of the nearest
        ancestor, assign it to this Shape and return this value."""
        # Find the correct color for this node
        if self._color is None:
            # Find parent color
            current_node: Compound | Shape | None = self
            while current_node is not None:
                parent_color = current_node._color
                if parent_color is not None:
                    break
                current_node = current_node.parent
            node_color = parent_color
        else:
            node_color = self._color
        self._color = node_color  # Set the node's color for next time
        return node_color

    @color.setter
    def color(self, value: ColorLike | None) -> None:
        """Set the shape's color"""
        self._color = Color(value) if value is not None else None

    @property
    def material(self) -> None | FinishedMaterial:
        """Get the shape's material.  If it's None, get the material of the nearest
        ancestor, assign it to this Shape and return this value."""
        node_material = None
        if self._material is None:
            current_node = self
            while current_node is not None:
                if getattr(current_node, "_material", None) is not None:
                    node_material = current_node._material
                    break
                current_node = getattr(current_node, "parent", None)
        else:
            node_material = self._material
        self._material = node_material
        return node_material

    @material.setter
    def material(self, value: FinishedMaterial | str | None) -> None:
        """Set the shape's material"""
        if value is None:
            self._material = None
        elif isinstance(value, FinishedMaterial):
            self._material = value
        elif isinstance(value, str):
            self._material = resolve_material(value)
        else:
            raise TypeError(
                f"Non supported type {type(value).__name__}, need FinishedMaterial, str or None"
            )

        if self._material is not None and self._material.pbr is not None:
            color = self._material.pbr.interpolate_color()
            if color:
                self.color = color

    def _made_by(self, history: ShapeHistory | None) -> Self:
        """Note the record of how this shape was made, for ``Select.LAST``/``NEW``."""
        self._history = history
        if history is not None and not self.is_empty:
            history.result = self.wrapped  # what the record describes (the latest, widest shape given it)
        return self

    def _history_here(self) -> ShapeHistory | None:
        return self._history

    @property
    def convexity(self) -> Convexity:
        """How the shape this was selected from sits around it (a Vertex, Edge or Face only); see
        :class:`~build_enums.Convexity`"""
        kind = None if self.is_empty else self.wrapped.kind
        if kind in ("vertex", "edge", "face"):
            from . import _convexity

            if kind == "vertex":
                return _convexity.vertex_convexity(self)
            if kind == "edge":
                return _convexity.edge_convexity(self)
            return _convexity.face_convexity(self)
        if kind is None and type(self).__name__ in ("Vertex", "Edge", "Face"):
            raise ValueError(f"an empty {type(self).__name__.lower()} has no convexity")
        raise ValueError(
            f"a {type(self).__name__} has no convexity - only a Vertex, Edge or "
            "Face selected from a larger shape does"
        )

    @property
    def is_interior(self) -> bool:
        """Is this (an Edge) a concave edge of the shape it was selected from?
        Equivalent to ``edge.convexity == Convexity.CONCAVE``."""
        return self.convexity == Convexity.CONCAVE

    @property
    def geom_type(self) -> GeomType:
        """Gets the underlying geometry type."""
        if self.is_empty:
            raise ValueError("Cannot determine geometry type of an empty shape")
        return GeomType.OTHER

    @property
    def is_manifold(self) -> bool:
        """Each non-degenerate edge is shared by exactly two faces, consistently oriented"""
        if self.is_empty:
            return False
        for top in get_top_level_topods_shapes(self.wrapped):
            if not _manifold(top):
                return False
        return True

    @property
    @deprecated("is_null is deprecated; use is_empty instead.")
    def is_null(self) -> bool:
        """True only for an empty shape (deprecated: use is_empty)"""
        return self.is_empty

    @property
    def is_valid(self) -> bool:
        """Is the shape valid (the active kernel's own check)"""
        if self.is_empty:
            return True
        for leaf in _leaves(self._wrapped):
            # a solid gets the full soundness check (closed, manifold, facing
            # out); a face or a shell, open by nature, the validity check alone
            if leaf.kind == "solid":
                if leaf.body._shape.check() is not None:
                    return False
            elif leaf.kind == "shell":
                if kb_.NK_native().check_valid(kb_.NK(), leaf.body._shape) is not None:
                    return False
            elif leaf.kind == "face":
                if kb_.NK_native().check_valid(kb_.NK(), kb_.face_sheet(leaf)._shape) is not None:
                    return False
        return True

    @property
    def global_location(self) -> Location:
        """The location of this Shape relative to the global coordinate system"""
        return reduce(lambda loc, n: loc * n.location, self.path, Location())

    @property
    def location(self) -> Location:
        """Get this Shape's Location"""
        self._needs_geometry("location")
        t = getattr(self._wrapped, "loc", None)
        return Location(TopLoc_Location(t)) if t is not None else Location()

    @location.setter
    def location(self, value: Location):
        """Set Shape's Location to value"""
        self.locate(value)

    @property
    def matrix_of_inertia(self) -> list[list[float]]:
        """The inertia matrix about the centre of mass (unit density)"""
        if self.is_empty:
            return [[0.0, 0.0, 0.0] for _ in range(3)]
        return _mass.matrix_of_inertia(self)

    @property
    def orientation(self) -> Vector:
        """Get the orientation component of this Shape's Location"""
        self._needs_geometry("orientation")
        return self.location.orientation

    @orientation.setter
    def orientation(self, rotations: VectorLike):
        """Set the orientation component of this Shape's Location to rotations"""
        if self.is_empty:
            return
        loc = self.location
        loc.orientation = Vector(rotations)
        self.location = loc

    @property
    def position(self) -> Vector:
        """Get the position component of this Shape's Location"""
        self._needs_geometry("position")
        return self.location.position

    @position.setter
    def position(self, value: VectorLike):
        """Set the position component of this Shape's Location to value"""
        if self.is_empty:
            return
        loc = self.location
        loc.position = Vector(value)
        self.location = loc

    @property
    def principal_properties(self) -> list[tuple[Vector, float]]:
        """The principal moments of inertia and their axes"""
        self._needs_geometry("principal axes")
        return _mass.principal_properties(self)

    @property
    def shape_type(self) -> Shapes:
        """Return the shape type string for this class"""
        if self.is_empty:
            for base in type(self).__mro__:
                if base.__name__ in Shape.inverse_shape_LUT:
                    return tcast(Shapes, base.__name__)
        return tcast(Shapes, Shape.shape_LUT[shapetype(self.wrapped)])

    @property
    def static_moments(self) -> tuple[float, float, float]:
        """The first moments of mass (Mx, My, Mz) of the shape (unit density)"""
        if self.is_empty:
            return (0.0, 0.0, 0.0)
        return _mass.static_moments(self)

    # ---- Class Methods ----

    @classmethod
    def register_shape_constructor(cls, shape_type: str, constructor: Callable) -> None:
        """Register a wrapper class for a node kind without importing it here"""
        cls.shape_constructors[shape_type] = constructor

    @classmethod
    def register_geometry_constructor(cls, geometry_type: type, constructor: Callable) -> None:
        """Register how a geometry class becomes a Shape, without importing it"""
        cls.geometry_constructors[geometry_type] = constructor

    @classmethod
    def as_shape(cls, obj: Shape | Vector | Location | Axis | Plane) -> Shape:
        """Return the Shape equivalent of a geometry object.

        Vector and Location become a Vertex, Axis an Edge and Plane a Face.
        A Shape is returned unchanged. Subclasses are honoured, so Pos and
        Rotation convert like the Location they derive from.
        """
        for geometry_type in type(obj).__mro__:
            constructor = cls.geometry_constructors.get(geometry_type)
            if constructor is not None:
                return constructor(obj)
        return tcast("Shape", obj)

    @classmethod
    def cast(cls, obj: Node) -> Shape:
        """Returns the right type of wrapper, given a node

        The empty compound has no type of its own, so a class asked to cast
        one returns the zero of that class.
        """
        if cls is not Shape and isinstance(obj, CompoundNode) and not obj.children:
            return cls._zero_class()()
        try:
            constructor = cls.shape_constructors[shapetype(obj)]
        except KeyError as exc:
            raise ValueError(f"Unable to cast {shapetype(obj)}") from exc
        return constructor(obj)

    @classmethod
    @abstractmethod
    def extrude(cls, obj: Shape, direction: VectorLike) -> Edge | Face | Shell | Solid | Compound:
        """Extrude a Shape in the provided direction."""

    # ---- Static Methods ----

    @staticmethod
    def _build_tree(
        shape: Node,
        tree: list,
        parent=None,
        limit: str = "vertex",
        show_center: bool = True,
    ) -> list:
        """Create an anytree copy of the node structure"""
        obj_type = Shape.shape_LUT[shape.kind]
        loc: Vector | Location
        if show_center:
            loc = Shape(shape).bounding_box().center()
        else:
            t = getattr(shape, "loc", None)
            loc = Location(TopLoc_Location(t)) if t is not None else Location()
        tree.append(Shape._DisplayNode(obj_type, id(shape), loc, parent))
        parent_node = tree[-1]
        for child in _child_nodes(shape):
            if Shape._ordered_shapes.index(child.kind) <= Shape._ordered_shapes.index(limit):
                Shape._build_tree(child, tree, parent_node, limit)
        return tree

    @staticmethod
    def _show_tree(root_node, show_center: bool) -> str:
        """Display an assembly or node anytree structure"""
        size_tuples = [(node.height, len(node.label)) for node in root_node.descendants]
        size_tuples.append((root_node.height, len(root_node.label)))
        # pylint: disable=cell-var-from-loop
        size_tuples_per_level = [
            list(filter(lambda ll: ll[0] == l, size_tuples))
            for l in range(root_node.height + 1)
        ]
        max_sizes_per_level = [
            max(4, max(l[1] for l in level)) for level in size_tuples_per_level
        ]
        level_sizes_per_level = [
            l + i * 4 for i, l in enumerate(reversed(max_sizes_per_level))
        ]
        tree_label_width = max(level_sizes_per_level) + 1

        result = ""
        for pre, _fill, node in RenderTree(root_node):
            treestr = f"{pre}{node.label}".ljust(tree_label_width)
            if hasattr(root_node, "address"):
                address = node.address
                name = ""
                loc = (
                    f"Center{node.position:.6g}"
                    if show_center
                    else f"Position{node.position:.6g}"
                )
            else:
                address = id(node)
                name = node.__class__.__name__.ljust(9)
                loc = (
                    f"Center{node.center():.6g}" if show_center else repr(node.location)
                )
            result += f"{treestr}{name}at {address:#x}, {loc}\n"
        return result

    @staticmethod
    def combined_center(
        objects: Iterable[Shape], center_of: CenterOf = CenterOf.MASS
    ) -> Vector:
        """combined center

        Calculates the center of a multiple objects.

        Raises:
            ValueError: CenterOf.GEOMETRY not implemented
        """
        objects = list(objects)
        if center_of == CenterOf.MASS:
            total_mass = sum(o.compute_volume() for o in objects)
            weighted_centers = [
                o.center(CenterOf.MASS).multiply(o.compute_volume()) for o in objects
            ]
            sum_wc = weighted_centers[0]
            for weighted_center in weighted_centers[1:]:
                sum_wc = sum_wc.add(weighted_center)
            middle = Vector(sum_wc.multiply(1.0 / total_mass))
        elif center_of == CenterOf.BOUNDING_BOX:
            total_mass = len(list(objects))
            weighted_centers = [obj.bounding_box().center() for obj in objects]
            sum_wc = weighted_centers[0]
            for weighted_center in weighted_centers[1:]:
                sum_wc = sum_wc.add(weighted_center)
            middle = Vector(sum_wc.multiply(1.0 / total_mass))
        else:
            raise ValueError("CenterOf.GEOMETRY not implemented")
        return middle

    @staticmethod
    def get_shape_list(shape: Shape, entity_type: str) -> ShapeList:
        """Helper to extract entities of a specific type from a shape."""
        if not shape:
            return ShapeList()
        shape_list = ShapeList()
        for node in shape.entities(entity_type):
            item = shape.__class__.cast(node)
            if item.wrapped is not node:
                # a class that rebuilds its node keeps the sub-shape's identity and Location
                for attr in ("tsh", "loc", "kept"):
                    if getattr(item.wrapped, attr, None) is None and getattr(node, attr, None) is not None:
                        setattr(item.wrapped, attr, getattr(node, attr))
                if getattr(item.wrapped, "tsh", None) is None:
                    item.wrapped.tsh = _topods.tshape(node)
            item._extracted_from(shape)  # pylint: disable=protected-access
            shape_list.append(item)
        return shape_list

    @staticmethod
    def get_single_shape(shape: Shape, entity_type: str) -> Shape:
        """Return the single entity of the requested type.

        Raises:
            ValueError: if the number of matching entities is not exactly one.
        """
        shape_list = Shape.get_shape_list(shape, entity_type)
        entity_count = len(shape_list)
        if entity_count != 1:
            raise ValueError(
                f"Expected exactly one {entity_type.lower()}, found {entity_count}"
            )
        return shape_list[0]

    @classmethod
    def register_composite_factory(cls, dimension: int | None, factory: Callable) -> None:
        """Register a composite constructor without importing it here."""
        cls.composite_factories[dimension] = factory

    @classmethod
    def make_composite(cls, shapes: Iterable[Shape], dimension: int | None = None) -> Shape:
        """Build the registered composite for a dimension."""
        shape_list = ShapeList(shapes)
        if dimension is None and shape_list:
            dimensions = {shape._dim for shape in shape_list}
            dimension = dimensions.pop() if len(dimensions) == 1 else None
        factory = cls.composite_factories.get(dimension) or cls.composite_factories.get(None)
        if factory is None:
            raise RuntimeError("Composite factory is not registered")
        composite = factory(shape_list)
        records = {id(s._history): s._history for s in shape_list if s._history}
        if len(records) == 1:
            composite._made_by(next(iter(records.values())))
        return composite

    @staticmethod
    def _operands(other: None | Shape | Iterable[Shape]) -> list[Shape]:
        """Flatten a boolean operand into its top-level shapes."""
        if other is None:
            return []
        return [
            shape
            for o in ([other] if isinstance(other, Shape) else other)
            if o is not None
            for shape in o.get_top_level_shapes()
        ]

    # ---- Operators ----

    def __add__(self, other):
        """fuse shape to self operator +"""
        summands = Shape._operands(other)
        if not summands:
            return self
        addend_dim = summands[0]._dim if self.is_empty else self._dim
        if addend_dim is None:
            raise ValueError("Dimensions of objects to add to are inconsistent")
        if not all(summand._dim == addend_dim for summand in summands):
            raise ValueError("Only shapes with the same dimension can be added")
        if self.is_empty:
            if len(summands) == 1:
                return summands[0]
            return summands[0].fuse(*summands[1:])
        return self.fuse(*summands)

    def __and__(self, other):
        """intersect shape with self operator &"""
        others = other if isinstance(other, (list, tuple)) else [other]
        shapes = [o for o in others if isinstance(o, Shape) and o.is_empty]
        shapes += Shape._operands([o for o in others if isinstance(o, Shape)])
        if self.is_empty or any(o.is_empty for o in shapes):
            return Shape._zero_of(self, *shapes)
        found = self.intersect(*others)
        if not found:
            return Shape._zero_of(self, *shapes)
        new_shape = found[0] if len(found) == 1 else Shape.make_composite(found)
        if new_shape._history is None:  # the record of the intersection: self was there, the others brought in
            new_shape._made_by(ShapeHistory().with_inputs([self.wrapped], [o.wrapped for o in shapes]))
        if SkipClean.clean:
            new_shape = new_shape.clean()
        self.copy_attributes_to(new_shape, ["wrapped", "_NodeMixin__children"])
        return new_shape

    def __sub__(self, other):
        """cut shape from self operator -"""
        subtrahends = Shape._operands(other)
        if not subtrahends:
            return self
        if self.is_empty:
            return Shape._zero_of(self, *subtrahends)
        minuend_dim = self._dim
        if minuend_dim is None or any(s._dim is None for s in subtrahends):
            raise ValueError("Dimensions of objects to subtract from are inconsistent")
        subtrahend_dims = [s._dim for s in subtrahends if s._dim is not None]
        if any(d < minuend_dim for d in subtrahend_dims):
            raise ValueError(
                f"Only shapes with equal or greater dimension can be subtracted: "
                f"not {type(self).__name__} ({minuend_dim}D) and "
                f"{type(other).__name__} ({min(subtrahend_dims)}D)"
            )
        return self.cut(*subtrahends)

    def __rmul__(self, other):
        """right multiply for positioning operator *"""
        return apply_location_like(self, other)

    # ---- copies and placement ----

    def __copy__(self) -> Self:
        """A copy sharing this shape's geometry (a partner), at its location, outside any assembly"""
        if self.is_empty:
            return self._placed(CompoundNode(()))
        return self._placed(_topods.located(self.wrapped, _topods.loc_of(self.wrapped)))

    def __deepcopy__(self, memo) -> Self:
        """A deep copy: new geometry records, the attributes deep copied, and the joints bound to the
        copy and connected within it. The record of how the shape was made is left behind."""

        def kernel_copy(node: Shape) -> Node:
            if node.children:  # rebuilt from the copied children
                return _empty_compound_at(getattr(node.wrapped, "loc", None))
            return _topods.mark_family(_topods.copied(node.wrapped), family)

        family = memo.setdefault("b3d_family", object())  # one deep copy: its shapes share their copies

        return self._copied(kernel_copy, memo, deep=True, keep_history=False)

    def _placed(self, wrapped: Node) -> Self:
        """A copy of self around an already placed node, outside any assembly; children are copied the same way"""
        return self._copied(
            lambda node: (
                wrapped
                if node is self
                else _topods.located(node.wrapped, _topods.loc_of(node.wrapped))
            )
        )

    def _transformed(self, transform: Callable[[Node], Node], trsf: gp_Trsf) -> Self:
        """A copy of self with its geometry transformed by ``trsf``; an assembly's children are transformed
        where it puts them, and its compound, rebuilt from them, sits at the origin"""

        def kernel_copy(node: Shape) -> Node:
            if node.children:  # rebuilt from the transformed children
                return _empty_compound_at(None)
            within = gp_Trsf()
            ancestor = node
            while ancestor is not self:
                ancestor = tcast(Shape, ancestor.parent)
                within = _topods.loc_of(ancestor.wrapped).Multiplied(within)
            return transform(_topods.moved(node.wrapped, within) if not kb_.is_identity(within)
                             else node.wrapped)

        # The record stays through a transform that keeps orientation: the kernel moves, rotates and scales
        # a body without renumbering it, so the copy answers Select.LAST / NEW as the shape it was made from
        # does (see _select). A mirror reverses the body and the kernel renumbers it: the record would pair
        # the wrong sub-shapes, so it goes (Select.LAST / NEW then refuse, as before).
        return self._copied(kernel_copy, keep_history=not trsf.IsNegative())

    def _copied(
        self,
        kernel_copy: Callable[[Shape], Node],
        copies: dict[int, Any] | None = None,
        *,
        deep: bool = False,
        keep_history: bool = True,
    ) -> Self:
        """A copy of self, its children and its joints around new nodes (the one copy routine behind
        relocation, transformation and deep copying)"""
        if copies is None:
            copies = {}
        result = self._copied_node(kernel_copy, copies, deep, keep_history)
        for original, placed in self._placed_pairs(result):
            if _JOINTS_KEY in original.__dict__:  # only the classes that can have joints
                # stored as it is (the joints setter would bind them afresh, moving them)
                placed.__dict__[_JOINTS_KEY] = copy.deepcopy(original.joints, copies)
                JointDict._adopt(placed)
        for _, placed in self._placed_pairs(result):
            for joint in getattr(placed, "joints", {}).values():
                if joint.connected_to is not None:
                    joint.connected_to = copies.get(id(joint.connected_to), joint.connected_to)
        return result

    def _copied_node(
        self,
        kernel_copy: Callable[[Shape], Node],
        copies: dict[int, Any],
        deep: bool,
        keep_history: bool,
    ) -> Self:
        """The node of ``_copied`` for self and, below it, its children's"""
        # pylint: disable=attribute-defined-outside-init
        cls = self.__class__
        result = cls.__new__(cls)
        copies[id(self)] = result
        for key, value in self.__dict__.items():
            if key in ("_wrapped", "_NodeMixin__parent", "_NodeMixin__children"):
                continue
            if key == _JOINTS_KEY:
                value = JointDict(result)  # bound to the copy once every node exists
            elif key in ("_history", "_history_at"):
                value = value if keep_history else None
            elif deep and key != "topo_path":
                value = copy.deepcopy(value, copies)
            result.__dict__[key] = value
        result._wrapped = kernel_copy(self)
        if self.children:
            result.children = [
                child._copied_node(kernel_copy, copies, deep, keep_history)
                for child in self.children
            ]
        return result

    def _placed_pairs(self, placed: Shape) -> Iterator[tuple[Shape, Shape]]:
        """Each node of self with its node in ``placed``, a copy of self"""
        yield self, placed
        for original, child in zip(self.children, placed.children):
            yield from original._placed_pairs(child)

    def __getstate__(self) -> dict[str, Any]:
        """The state to pickle: without the history record, the parent, and the compound an assembly
        rebuilds from its children"""
        state = self.__dict__.copy()
        state["_history"] = None
        state.pop("_history_at", None)
        state.pop("_NodeMixin__parent", None)
        if self.children:
            state["_wrapped"] = _empty_compound_at(getattr(self.wrapped, "loc", None))
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the pickled state, reattaching the children of an assembly"""
        self.__dict__.update(state)
        children = state.get("_NodeMixin__children")
        if children:
            for child in children:
                child.__dict__["_NodeMixin__parent"] = self
            self._rebuild_from_children()

    def _rebuild_from_children(self) -> None:
        """Rebuild the node from the children; only a Compound has any"""

    def __eq__(self, other) -> bool:
        """Same geometry record at the same Location (orientations may differ)"""
        if isinstance(other, Shape):
            if self.is_empty or other.is_empty:
                return self.is_empty and other.is_empty and type(self) is type(other)
            return self.is_same(other)
        return NotImplemented

    def __hash__(self) -> int:
        """Return hash code"""
        if self.is_empty:
            return hash(type(self))
        return hash(_topods.identity_key(self.wrapped))

    def is_equal(self, other: Shape) -> bool:
        """Same geometry record, Location and orientation. Also see :py:meth:`is_same`."""
        if self.is_empty or not other:
            return False
        return _topods.is_equal(self.wrapped, other.wrapped)

    def is_same(self, other: Shape) -> bool:
        """Same geometry record and Location; orientations may differ. Also see :py:meth:`is_equal`"""
        if self.is_empty or not other:
            return False
        return _topods.is_same(self.wrapped, other.wrapped)

    def locate(self, loc: Location) -> Self:
        """Apply a location in absolute sense to self"""
        if not self.is_empty:
            self._wrapped = self._relocated_node(loc.wrapped.Transformation(), absolute=True)
        return self

    def located(self, loc: Location) -> Self:
        """A copy of self at an absolute location, sharing the original's geometry"""
        if self.is_empty:
            return self._placed(CompoundNode(()))
        return self._placed(self._relocated_node(loc.wrapped.Transformation(), absolute=True))

    def move(self, loc: Location) -> Self:
        """Apply a location in relative sense (i.e. update current location) to self"""
        if not self.is_empty:
            self._wrapped = self._relocated_node(loc.wrapped.Transformation(), absolute=False)
        return self

    def moved(self, loc: Location | Plane) -> Self:
        """A copy of self moved relative to its current location, sharing its geometry"""
        if isinstance(loc, Plane):
            loc = loc.location
        if self.is_empty:
            return self._placed(CompoundNode(()))
        return self._placed(self._relocated_node(loc.wrapped.Transformation(), absolute=False))

    def _relocated_node(self, trsf: gp_Trsf, absolute: bool) -> Node:
        """self's node at a new Location; an assembly's from its children"""
        if absolute:
            return _topods.located(self.wrapped, trsf)
        return _topods.moved(self.wrapped, trsf)

    def _apply_transform(self, transformation: gp_Trsf) -> Self:
        """A copy of self with new geometry transformed under its unchanged location"""
        if self.is_empty:
            return self
        shape_copy = self._transformed(lambda node: _topods.transformed(node, transformation), transformation)
        for _, placed in self._placed_pairs(shape_copy):
            for joint in getattr(placed, "joints", {}).values():
                joint._transform(transformation)
        return shape_copy

    def translate(self, vector: VectorLike, transform: bool = False) -> Self:
        """Translates this shape (a move, or with transform=True new geometry)"""
        if self.is_empty:
            return self
        transformation = gp_Trsf()
        transformation.SetTranslation(Vector(vector).wrapped)
        if transform:
            return self._apply_transform(transformation)
        return self.moved(Location(TopLoc_Location(transformation)))

    def rotate(self, axis: Axis, angle: float, transform: bool = False) -> Self:
        """Rotates a copy of the shape around an axis (angle in degrees)"""
        if self.is_empty:
            return self
        transformation = gp_Trsf()
        transformation.SetRotation(axis.wrapped, angle * DEG2RAD)
        if transform:
            return self._apply_transform(transformation)
        return self.moved(Location(TopLoc_Location(transformation)))

    def scale(self, factor: float | tuple[float, float, float], about: VectorLike | None = None) -> Self:
        """Scale this shape about a point (default: its location's position)"""
        if self.is_empty:
            return self
        about_point = self.location.position if about is None else Vector(about)
        if isinstance(factor, (int, float)):
            transformation = gp_Trsf()
            transformation.SetScale(about_point.to_pnt(), float(factor))
            return self._apply_transform(transformation)
        if (
            isinstance(factor, tuple)
            and len(factor) == 3
            and all(isinstance(scale, (int, float)) for scale in factor)
        ):
            sv = Vector(factor)
            scale_matrix = Matrix(
                [
                    [sv.X, 0.0, 0.0, about_point.X * (1 - sv.X)],
                    [0.0, sv.Y, 0.0, about_point.Y * (1 - sv.Y)],
                    [0.0, 0.0, sv.Z, about_point.Z * (1 - sv.Z)],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            return self.transform_geometry(scale_matrix)
        raise ValueError("factor must be a float or a three tuple of float")

    def mirror(self, mirror_plane: Plane | None = None) -> Self:
        """Applies a mirror transform to this Shape (does not duplicate it about the plane)"""
        if not mirror_plane:
            mirror_plane = Plane.XY
        if self.is_empty:
            return self
        from build123d._gp import gp_Ax2

        transformation = gp_Trsf()
        transformation.SetMirror(gp_Ax2(mirror_plane.origin.to_pnt(), mirror_plane.z_dir.to_dir()))
        return self._apply_transform(transformation)

    def to_splines(self, degree: int = 3, tolerance: float = 1e-3, nurbs: bool = False) -> Self:
        """All the geometry as B-splines (Edge and Wire convert their curves; faces need a surface
        conversion the kernel does not offer yet: refused)"""
        if self.is_empty:
            raise ValueError("Cannot approximate an empty shape")
        from build123d.topology import _bridge

        raise _bridge.unsupported(f"{type(self).__name__}.to_splines (B-spline surfaces)",
                                  "Edge.to_splines / Wire.to_splines convert curves")

    def transform_geometry(self, t_matrix: Matrix) -> Self:
        """Apply an affine transform (a copy with the geometry transformed; stretches and shears too)"""
        if self.is_empty:
            return self
        trsf = t_matrix.wrapped
        if not isinstance(trsf, gp_Trsf):
            trsf = trsf.Trsf()
        return self._transformed(lambda node: _topods.transformed(node, trsf), trsf)

    def transform_shape(self, t_matrix: Matrix) -> Self:
        """Apply a rigid / similarity transform keeping the geometry types (a rigid one moves the shape)"""
        if self.is_empty:
            return self
        trsf = t_matrix.wrapped.Trsf()
        if _topods.relocation(trsf):
            return self._transformed(lambda node: _topods.moved(node, trsf), trsf)
        return self._transformed(lambda node: _topods.transformed(node, trsf), trsf)

    def transformed(self, rotate: VectorLike = (0, 0, 0), offset: VectorLike = (0, 0, 0)) -> Self:
        """Rotate (degrees about X, Y, Z) and translate a copy of the shape"""
        from build123d._gp import gp_Ax1

        rotate_vector = Vector(rotate).multiply(DEG2RAD)
        t_rx = gp_Trsf()
        t_rx.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), rotate_vector.X)
        t_ry = gp_Trsf()
        t_ry.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)), rotate_vector.Y)
        t_rz = gp_Trsf()
        t_rz.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), rotate_vector.Z)
        t_o = gp_Trsf()
        t_o.SetTranslation(Vector(offset).wrapped)
        return self._apply_transform(t_o * t_rx * t_ry * t_rz)

    # ---- Instance Methods ----

    def compute_volume(self) -> float:
        """The volume of the shape: of a solid its volume, of a face or shell its area, of an edge its length
        (the measure of its own dimension, as OCCT's GProp computes it)"""
        if not self or self.wrapped.kind == "vertex":
            return 0.0
        return _measure(self)

    def compute_mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        """Calculates the 'mass' of an object from its volume and material density"""
        if not self:
            return 0.0
        volume = self.volume
        if volume == 0:
            return 0.0
        density_kg_m3 = None
        if isinstance(self.material, FinishedMaterial):
            density_kg_m3 = self.material.material.density  # kg/m^3
        if density_kg_m3 is None:
            raise ValueError("Shape's density is missing")
        if density_kg_m3 == 0:
            warnings.warn("Shape's density is 0")
            return 0.0
        density = density_kg_m3 * UNITS_PER_KILOGRAM[mass_unit] / UNITS_PER_METER[length_unit] ** 3
        return volume * density

    def bounding_box(self, tolerance: float | None = None, optimal: bool = True) -> BoundBox:
        """Create a bounding box for this Shape."""
        return BoundBox(self, tolerance=tolerance, optimal=optimal)

    def oriented_bounding_box(self) -> OrientedBoundBox:
        """Create an oriented bounding box for this Shape."""
        return OrientedBoundBox(self)

    def clean(self) -> Self:
        """clean

        Remove internal edges: faces on one plane / cylinder sharing an edge are merged into one

        Returns:
            Shape: Original object with extraneous internal edges removed
        """
        if self.is_empty:
            return self
        from . import _clean

        try:
            node = _clean.clean_node(self.wrapped)
        except Exception:  # pylint: disable=broad-exception-caught  # (as upstream: clean is best effort)
            warnings.warn(f"Unable to clean {self}", stacklevel=2)
            return self
        if node is not self.wrapped:
            self.wrapped = node
        return self

    def closest_points(self, other: Shape | VectorLike) -> tuple[Vector, Vector]:
        """Points on two shapes where the distance between them is minimal"""
        return self.distance_to_with_closest_points(other)[1:3]

    def compound(self) -> Compound:
        """Return the Compound"""
        return Shape.get_single_shape(self, "Compound")

    def compounds(self) -> ShapeList[Compound]:
        """compounds - all the compounds in this Shape"""
        return ShapeList()

    def copy_attributes_to(self, target: Shape, exceptions: Iterable[str] | None = None):
        """Copy common object attributes to target (preset attributes of target are not overridden)"""
        attrs1 = set(self.__dict__.keys())
        attrs2 = set(target.__dict__.keys())
        common_attrs = attrs1 & attrs2
        common_attrs.discard("_history")
        common_attrs.discard("_history_at")
        common_attrs.discard("_NodeMixin__parent")
        if exceptions is not None:
            common_attrs -= set(exceptions)
            if "joints" in exceptions:
                common_attrs.discard("_joints")
        for attr in common_attrs:
            if attr in ("joints", "_joints"):
                if not getattr(target, "joints"):
                    target.joints = JointDict(target, copy.deepcopy(dict(self.joints)))
                else:
                    JointDict._adopt(target)
            elif not getattr(target, attr):
                setattr(target, attr, getattr(self, attr))

    def center(self, center_of: CenterOf = CenterOf.MASS) -> Vector:
        """Center of the shape"""
        self._needs_geometry("center")
        if center_of == CenterOf.BOUNDING_BOX:
            return self.bounding_box().center()
        return self._center_of_mass()

    @staticmethod
    def _weighted_centre(parts: list[tuple[float, Vector]]) -> Vector | None:
        """The mean of the parts' centres weighted by their measures, None for no measure.

        Taken about the first centre, each coordinate divided by the total: one part's
        centre comes back as it is (a box's centre 6 is 6, not 6 * v * (1 / v))."""
        tot = sum(w for w, _ in parts)
        if not tot:
            return None
        c0 = parts[0][1]
        return Vector(*(getattr(c0, a) + sum(w * (getattr(c, a) - getattr(c0, a)) for w, c in parts) / tot
                        for a in "XYZ"))

    def _center_of_mass(self) -> Vector:
        leaves = _leaves(self._wrapped)
        solids = [l for l in leaves if l.kind == "solid"]
        if solids:
            parts = []
            for s in solids:
                _, vol, c = s.body._mass()
                parts.append((vol, Vector(c)))
            c = self._weighted_centre(parts)
            return c if c is not None else Vector(*kb_.node_bbox(solids[0])[0])
        faces = self.faces()
        if faces:
            parts = []
            for f in faces:
                a, c = kb_.face_props(f.wrapped)
                parts.append((a, Vector(c)))
            c = self._weighted_centre(parts)
            return c if c is not None else Vector()
        edges = self.edges()
        if edges:
            c = self._weighted_centre([(e.length, e._mid_mass()) for e in edges])
            return c if c is not None else edges[0].position_at(0)
        verts = self.vertices()
        return sum((Vector(v) for v in verts), Vector()) / max(1, len(verts))

    def cut(self, *to_cut: Shape) -> Self | Compound:
        """Remove the positional arguments from this Shape."""
        return self._bool_op((self,), to_cut, "cut")

    def fuse(self, *to_fuse: Shape, glue: bool = False, tol: float | None = None) -> Self | Compound:
        """Fuse a sequence of shapes into a single shape."""
        return self._bool_op((self,), to_fuse, "fuse")

    def distance(self, other: Shape) -> float:
        """Minimal distance between two shapes"""
        if self.is_empty or not other:
            raise ValueError("Cannot calculate distance to or from an empty shape")
        return self.distance_to(other)

    def distance_to(self, other: Shape | VectorLike) -> float:
        """Minimal distance between two shapes"""
        if type(self).distance_to_with_closest_points is not Shape.distance_to_with_closest_points:
            return self.distance_to_with_closest_points(other)[0]     # a subclass's own (exact) measure
        if self.is_empty or (isinstance(other, Shape) and not other):
            raise ValueError("Cannot calculate distance to or from an empty shape")
        other_shape = other if isinstance(other, Shape) else _cls("Vertex")(Vector(other))
        return _distance.closest(self, other_shape, points=False)[0]

    def distance_to_with_closest_points(self, other: Shape | VectorLike) -> tuple[float, Vector, Vector]:
        """Minimal distance between two shapes and the points on each shape"""
        if self.is_empty or (isinstance(other, Shape) and not other):
            raise ValueError("Cannot calculate distance to or from an empty shape")
        other_shape = other if isinstance(other, Shape) else _cls("Vertex")(Vector(other))
        return _distance.closest(self, other_shape)

    def distances(self, *others: Shape) -> Iterator[float]:
        """Minimal distances to between self and other shapes"""
        if self.is_empty:
            raise ValueError("Cannot calculate distance to or from an empty shape")
        for other_shape in others:
            if not other_shape:
                raise ValueError("Cannot calculate distance to or from an empty shape")
            yield self.distance_to(other_shape)

    # sub-shapes

    def _select(self, shapes: ShapeList[T], select: Select = Select.ALL) -> ShapeList[T]:
        """Narrow a list of this shape's sub-shapes by what the last operation did."""
        if select == Select.ALL:
            return shapes
        if self._history is None:
            raise ValueError(
                f"Select.{select.name} needs a record of how this shape was made, "
                "and this one has none - it is the result of no recorded operation"
            )
        record = self._history
        # a placed or transformed copy carries the record of the shape it was made from: its sub-shapes
        # answer as their counterparts in that shape do
        base = record.result
        if base is not None and not self.is_empty and self.wrapped is not base:
            from .history import correspondence

            back = correspondence(self.wrapped, base)

            def of(s):
                return back.get(_topods.identity_key(s.wrapped), s.wrapped)
        else:
            def of(s):
                return s.wrapped
        if select == Select.LAST:
            return ShapeList(s for s in shapes if record.is_last(of(s)))
        if select == Select.NEW:
            return ShapeList(s for s in shapes if record.is_new(of(s)))
        raise ValueError(f"Invalid input, must be one of {[s.name for s in Select]}")

    def entities(self, topo_type: Shapes) -> list[Node]:
        """Return all of the sub nodes of the given type"""
        if self.is_empty:
            return []
        return _topods_entities(self.wrapped, topo_type)

    def vertex(self) -> Vertex:
        """Return the Vertex"""
        return Shape.get_single_shape(self, "Vertex")

    def vertices(self, select: Select = Select.ALL) -> ShapeList[Vertex]:
        """vertices - all the vertices in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Vertex"), select)

    def edge(self) -> Edge:
        """Return the Edge"""
        return Shape.get_single_shape(self, "Edge")

    def edges(self, select: Select = Select.ALL) -> ShapeList[Edge]:
        """edges - all the edges in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Edge"), select)

    def wire(self) -> Wire:
        """Return the Wire"""
        return Shape.get_single_shape(self, "Wire")

    def wires(self, select: Select = Select.ALL) -> ShapeList[Wire]:
        """wires - all the wires in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Wire"), select)

    def face(self) -> Face:
        """Return the Face"""
        return Shape.get_single_shape(self, "Face")

    def faces(self, select: Select = Select.ALL) -> ShapeList[Face]:
        """faces - all the faces in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Face"), select)

    def shell(self) -> Shell:
        """Return the Shell"""
        return Shape.get_single_shape(self, "Shell")

    def shells(self, select: Select = Select.ALL) -> ShapeList[Shell]:
        """shells - all the shells in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Shell"), select)

    def solid(self) -> Solid:
        """Return the Solid"""
        return Shape.get_single_shape(self, "Solid")

    def solids(self, select: Select = Select.ALL) -> ShapeList[Solid]:
        """solids - all the solids in this Shape, or those selected by ``select``"""
        return self._select(Shape.get_shape_list(self, "Solid"), select)

    def get_top_level_shapes(self) -> ShapeList[Shape]:
        """The first level of non-compound shapes (nested compounds looked through)"""
        if self.is_empty:
            return ShapeList()
        return ShapeList(self.__class__.cast(s) for s in get_top_level_topods_shapes(self.wrapped))

    def faces_intersected_by_axis(self, axis: Axis, tol: float = 1e-4) -> ShapeList[Face]:
        """The faces of this Shape the axis's line crosses, sorted by distance from axis.position"""
        if self.is_empty:
            return ShapeList()
        from . import _intersect

        hits = _intersect.line_face_hits(self, axis, tol)
        return ShapeList([self.__class__.cast(face) for face, _ in hits])

    def fix(self) -> Self:
        """fix - try to fix shape if not valid"""
        return self

    # booleans

    def intersect(
        self,
        *to_intersect: Shape | Vector | Location | Axis | Plane,
        tolerance: float = 1e-6,
        include_touched: bool = False,
    ) -> ShapeList:
        """Find where bodies/interiors meet (overlap or crossing geometry).

        Semantics:
            - Multiple arguments use AND (chaining): c.intersect(s1, s2) = c ∩ s1 ∩ s2
            - Compound arguments use OR (distribution): c.intersect(Compound([s1, s2]))
              = (c ∩ s1) ∪ (c ∩ s2)

        Returns:
            ShapeList of intersection results, empty if there is no intersection
        """
        if not to_intersect or self.is_empty:
            return ShapeList()
        if any(isinstance(obj, Shape) and obj.is_empty for obj in to_intersect):
            return ShapeList()
        for obj in to_intersect:
            if not isinstance(obj, (Shape, Vector, Location, Axis, Plane)):
                raise ValueError(f"Unsupported type for intersect: {type(obj)}")
        common_set = ShapeList([self])
        for other in to_intersect:
            next_set: ShapeList = ShapeList()
            for obj in common_set:
                result = obj._intersect(other, tolerance, include_touched)
                if result:
                    next_set.extend(result.expand())
            if not next_set:
                return ShapeList()
            common_set = ShapeList(dict.fromkeys(next_set))
        return common_set

    def _intersect(
        self,
        other: Shape | Vector | Location | Axis | Plane,
        tolerance: float = 1e-6,
        include_touched: bool = False,
    ) -> ShapeList | None:
        """Single-object intersection (by the dimensions of the two shapes)"""
        from . import _intersect

        return _intersect.intersect(self, other, tolerance, include_touched)

    def touch(self, other: Shape, tolerance: float = 1e-6) -> ShapeList:
        """Find boundary contacts between this shape and another"""
        from . import _intersect

        return _intersect.touch(self, other, tolerance)

    def project_faces(self, faces: list | Compound, path, start: float = 0) -> ShapeList:
        """Project a row of planar faces (drawn on Plane.XY) onto this shape along a path on it (upstream's
        contract): each face lands by its x position along the path from ``start``, round a closed path past
        its end, stood clear above the surface at its point (x along the path's tangent, z along the surface
        normal there) and projected back along that normal with Face.project_to_shape, the nearest surface
        met kept. The normal is that of the faces the path point lies on; off the shape, that of the surface a
        ray from the point toward the shape's centre meets first. A face spanning faces of the target comes back
        as a Shell."""
        path_length = path.length
        shape_center = self.center()
        if not isinstance(faces, (list, tuple)) and not faces.is_empty and faces.wrapped.kind == "compound":
            faces = faces.faces()
        first_face_min_x = faces[0].bounding_box().min.X
        target_faces = self.faces()
        logger.debug("projecting %d face(s)", len(faces))
        projected_faces = []
        for face in faces:
            bbox = face.bounding_box()
            face_center_x = (bbox.min.X + bbox.max.X) / 2
            relative_position_on_wire = start + (face_center_x - first_face_min_x) / path_length
            if path.is_closed:
                relative_position_on_wire %= 1.0
            path_position = path.position_at(relative_position_on_wire)
            path_tangent = path.tangent_at(relative_position_on_wire)
            surface_point = path_position
            surface_normal = sum(
                (tf.normal_at(path_position) for tf in target_faces if tf.distance_to(path_position) < TOLERANCE),
                Vector(),
            )
            if surface_normal.length < TOLERANCE:
                projection_axis = Axis(path_position, shape_center - path_position)
                surface_point, surface_normal = self.find_intersection_points(projection_axis)[0]
            surface_normal = surface_normal.normalized()
            # stood clear of the surface first: a face touching the target leaves it to rounding which surface
            # is met first
            clearance = 0.5 * max(bbox.size.X, bbox.size.Y)
            surface_normal_plane = Plane(origin=surface_point + surface_normal * clearance, x_dir=path_tangent,
                                         z_dir=surface_normal)
            projection_face = surface_normal_plane.from_local_coords(face.moved(Location((-face_center_x, 0, 0))))
            logger.debug("projecting face at %0.2f", relative_position_on_wire)
            projected_faces.append(projection_face.project_to_shape(self, surface_normal * -1)[0])
        logger.debug("finished projecting '%d' faces", len(faces))
        return ShapeList(projected_faces)

    def _bool_op(self, args: Iterable[Shape], tools: Iterable[Shape], operation: str) -> Self | Compound:
        """Generic boolean operation: operation is "fuse", "cut" or "common" (upstream passes the OCCT
        algorithm object; the faber backend names it)"""
        op = _bool_name(operation)
        args = list(args)
        tools = list(tools)
        sources = [self] + args
        if op != "cut":
            sources += tools
        order_dict = {type(s): type(s).order for s in sources if hasattr(type(s), "order")}
        highest_order = sorted(order_dict.items(), key=lambda item: item[1])[-1]
        base = args[0] if args else self

        arg = [o for o in args if not o.is_empty]
        tool = [o for o in tools if not o.is_empty]

        topo_result: Node | None = None
        if op == "cut":
            if not arg:
                return Shape._zero_of(self, *Shape._operands(args), *Shape._operands(tools))
            if not tool:
                topo_result = arg[0].wrapped if len(arg) == 1 else CompoundNode([o.wrapped for o in arg])
        elif op == "fuse":
            if not tool:
                topo_result = arg[0].wrapped if len(arg) == 1 else CompoundNode([o.wrapped for o in arg])
            elif not arg:
                topo_result = tool[0].wrapped if len(tool) == 1 else CompoundNode([o.wrapped for o in tool])
        elif op == "common":
            if not tool or not arg:
                return Shape._zero_of(self, *Shape._operands(args), *Shape._operands(tools))

        history = ShapeHistory().with_inputs((o.wrapped for o in arg), (o.wrapped for o in tool))
        if topo_result is None:
            topo_result = _booleans.run(op, arg, tool, merge=SkipClean.clean)
            if topo_result is None:
                topo_result = CompoundNode(())
            if SkipClean.clean:
                from . import _clean

                try:
                    topo_result = _clean.clean_node(topo_result)
                except Exception:  # pylint: disable=broad-exception-caught  # (as upstream)
                    warnings.warn("Boolean operation unable to clean", stacklevel=2)

        if isinstance(topo_result, CompoundNode):
            topo_result = unwrap_topods_compound(topo_result, True)
        if isinstance(topo_result, CompoundNode) and not topo_result.children and highest_order[1] == 4:
            return highest_order[0]._zero_class()()

        if isinstance(topo_result, CompoundNode) and highest_order[1] != 4:
            results = ShapeList(
                highest_order[0].cast(s) for s in get_top_level_topods_shapes(topo_result)
            )
            for result in results:
                base.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
                result._made_by(history)
            result = Shape.make_composite(results, highest_order[1])
            base.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
            return result._made_by(history)

        result = highest_order[0].cast(topo_result)
        base.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result._made_by(history)

    def _bool_op_list(self, args: Iterable[Shape], tools: Iterable[Shape], operation: str) -> ShapeList:
        """Generic boolean operation that always returns ShapeList."""
        result = self._bool_op(args, tools, operation)
        if result.is_empty:
            return ShapeList()
        if isinstance(result.wrapped, CompoundNode):
            pieces = result.get_top_level_shapes()
            for piece in pieces:
                piece._made_by(result._history)
            return pieces
        return ShapeList([result])

    def _ocp_section(self: Shape, other: Shape) -> tuple[ShapeList[Vertex], ShapeList[Edge]]:
        """The section of two shapes: the vertices and edges where they meet (upstream's
        BRepAlgoAPI_Section)"""
        if self.is_empty or not other:
            return (ShapeList(), ShapeList())
        from . import _intersect

        verts, edges = _intersect.section(self, other)
        vertices = [self.__class__.cast(v) for v in verts]
        return (ShapeList(dict.fromkeys(vertices)), ShapeList(self.__class__.cast(e) for e in edges))

    # output

    def mesh(self, tolerance: float, angular_tolerance: float = 0.1):
        """Triangulation is made when asked for (tessellate); nothing is stored on the shape"""
        if self.is_empty:
            raise ValueError("Cannot mesh an empty shape")

    def tessellate(self, tolerance: float, angular_tolerance: float = 0.1) -> tuple[list[Vector], list[tuple[int, int, int]]]:
        """General triangulated approximation"""
        if self.is_empty:
            raise ValueError("Cannot tessellate an empty shape")
        pos, tris = kb_.mesh(self._wrapped, tolerance)
        return [Vector(p) for p in pos], [tuple(t) for t in tris]

    def tessellate_with_uvs(self, tolerance: float, angular_tolerance: float = 0.1, atlas_packing: bool = True,
                            atlas_gutter: float = 0.0):
        """Triangulated approximation with per-vertex normals and UV coordinates (vertices, triangles, normals,
        uvs): per-face meshes by the active kernel, UVs from each face's surface parameters normalised to
        [0, 1], optionally packed into one atlas (build123d._exchange_common)."""
        from build123d._exchange_common import tessellate_with_uvs

        return tessellate_with_uvs(self, tolerance, angular_tolerance, atlas_packing, atlas_gutter)

    def split(self, tool, keep: Keep = Keep.TOP):
        """split

        Split this shape by the provided plane, face or shell, or by several of them at once
        (several tools require keep=Keep.ALL).
        """
        tools = [tool] if isinstance(tool, (Plane, Shape)) else list(tool)
        if not tools:
            raise ValueError("Can't split without a tool")
        if any(isinstance(t, Shape) and t.is_empty for t in tools):
            raise ValueError("Can't split with an empty tool")
        if self.is_empty:
            nothing = self._zero_class()()
            if keep == Keep.ALL:
                return ShapeList()
            return (nothing, nothing) if keep == Keep.BOTH else nothing
        if keep in [Keep.INSIDE, Keep.OUTSIDE]:
            raise ValueError(f"{keep} is invalid")
        if len(tools) > 1 and keep != Keep.ALL:
            raise ValueError(
                "Several tools leave the pieces with no top or bottom; use keep=Keep.ALL"
            )
        from . import _split

        history = ShapeHistory().with_inputs([self.wrapped], [])
        tops, bottoms = _split.split(self, tools, keep == Keep.ALL)
        if keep == Keep.ALL:
            return ShapeList(self._pieces(tops + bottoms, history))
        top = self._one_or_list(self._pieces(self._split_side(tops), history))
        bottom = self._one_or_list(self._pieces(self._split_side(bottoms), history))
        if keep == Keep.BOTH:
            return (top, bottom)
        if keep == Keep.TOP:
            return top
        if keep == Keep.BOTTOM:
            return bottom
        raise ValueError(f"Unsupported Keep value {keep}")  # pragma: no cover

    def _split_side(self, parts: list[Node]) -> list[Node]:
        """The pieces on one side of a split, reassembled; as they are by default."""
        return parts

    def _pieces(self, parts: Iterable[Node], history: ShapeHistory | None) -> list[Shape]:
        """Nodes an operation on this shape made, as shapes of this class that carry its attributes"""
        pieces = [self.__class__.cast(part)._made_by(history) for part in parts]
        for piece in pieces:
            self.copy_attributes_to(piece, ["wrapped", "_NodeMixin__children"])
        return pieces

    def _one_or_list(self, pieces: list[Shape]) -> Shape | list[Shape]:
        """None: the empty shape of this class; one: it; else the list"""
        if not pieces:
            return self._zero_class()()
        return pieces[0] if len(pieces) == 1 else pieces

    def radius_of_gyration(self, axis: Axis) -> float:
        """The radius of gyration of the shape about an axis (unit density)"""
        self._needs_geometry("radius of gyration")
        return _mass.radius_of_gyration(self, axis)

    def show_topology(
        self,
        limit_class: Literal["Compound", "Edge", "Face", "Shell", "Solid", "Vertex", "Wire"] = "Vertex",
        show_center: bool | None = None,
    ) -> str:
        """Display the internal structure of a Compound 'assembly' or Shape"""
        if not self.is_empty and isinstance(self.wrapped, CompoundNode) and self.children:
            show_center = False if show_center is None else show_center
            result = Shape._show_tree(self, show_center)
        else:
            tree = Shape._build_tree(self.wrapped, tree=[], limit=Shape.inverse_shape_LUT[limit_class])
            show_center = True if show_center is None else show_center
            result = Shape._show_tree(tree[0], show_center)
        return result

    def _repr_html_(self):
        """Jupyter 3D representation support (as upstream: VTK when installed)"""
        # pylint: disable=import-outside-toplevel
        from build123d.jupyter_tools import shape_to_html, has_vtk

        if has_vtk:
            return shape_to_html(self)._repr_html_()
        return repr(self)


_JOINTS_KEY = "_joints"


def _bool_name(operation: Any) -> str:
    if isinstance(operation, str):
        name = operation.lower()
    else:
        name = type(operation).__name__.lower()
    for key, value in (("cut", "cut"), ("fuse", "fuse"), ("common", "common"), ("intersect", "common")):
        if key in name:
            return value
    raise ValueError(f"Unsupported boolean operation {operation!r}")


def _child_nodes(node: Node) -> list[Node]:
    """A node's direct sub-shapes, as TopoDS_Iterator lists them"""
    k = node.kind
    if k == "compound":
        return list(node.children)
    if k == "solid":
        return _nodes_of_kind(node, "shell")
    if k == "shell":
        return _nodes_of_kind(node, "face")
    if k == "face":
        return _nodes_of_kind(node, "wire")
    if k == "wire":
        return list(node.edges)
    if k == "edge":
        return _nodes_of_kind(node, "vertex")
    return []


def _manifold(node: Node) -> bool:
    """Every non-degenerate edge of every face shared by exactly two faces, used once each way"""
    k = node.kind
    if k not in ("solid", "shell", "face"):
        return True
    if k == "face":
        return False
    P = node.body
    uses: dict[int, list[bool]] = {}
    for f in range(len(P._faces)):
        for lp in P._loops()[f]:
            for ei, fwd in lp:
                uses.setdefault(ei, []).append(fwd)
    for rec in P._edges:
        if getattr(rec, "degenerate", False):
            continue
        u = uses.get(rec.index, [])
        if len(u) != 2:
            return False
    # orientation: a solid the kernel accepts as one closed solid is consistently oriented (the loop flags
    # of faces a boolean reversed keep their surface's sense, so they cannot be compared directly)
    if k == "solid":
        return P._shape.counts()["solids"] > 0

    return True


def _measure(shape: Shape) -> float:
    dims = {_TOPODS_DIM[l.kind] for l in _leaves(shape.wrapped)}
    if 3 in dims:
        return shape.volume
    if 2 in dims:
        return shape.area
    if 1 in dims:
        return sum(_cls("Edge")(e).length for e in _topods_entities(shape.wrapped, "edge"))
    return 0.0


def _nodes_of_kind(leaf: Node, kind: str) -> list[Node]:
    """Sub-nodes of one kind under a non-compound node, in OCCT's traversal order, each carrying the leaf's
    Location and a key of the record it is in the leaf (topology/_topods.py)"""
    out = _raw_nodes_of_kind(leaf, kind)
    if leaf.kind == kind or not out:
        return out
    root = _topods.root_of(leaf)
    for n in out:
        _topods.mark_sub(leaf, n, root)
    return out


def _raw_nodes_of_kind(leaf: Node, kind: str) -> list[Node]:
    k = leaf.kind
    if k == kind:
        return [leaf]
    if kind == "compound":
        return []
    if k in ("solid", "shell"):
        P = leaf.body
        if kind == "solid":
            return []
        if kind == "shell":
            if k != "solid":
                return []
            sh = ShellNode(P)
            sh.tsh = ("sh", _topods.body_token(P))
            return [sh]
        pres = _order.presentation(P, getattr(leaf, "loc", None))
        if kind == "face":
            if pres is not None:
                return [FaceNode(P, i) for i in pres.faces]
            return kb_.body_faces(P)
        if kind == "edge":
            if pres is not None:
                out = []
                for ei, fwd in pres.edges:
                    pieces = kb_.edge_pieces(P, ei) if fwd else kb_._rev_pieces(P)[ei]
                    out.append(EdgeNode(pieces, (P, ei), fwd))
                return out
            return _body_edges_traversed(P)
        if kind == "wire":
            out = []
            order = pres.faces if pres is not None else range(len(P._faces))
            for fi in order:
                for li, w in enumerate(kb_.face_wire_nodes(FaceNode(P, fi))):
                    w.tsh = ("w", _topods.body_token(P), fi, li)
                    out.append(w)
            return out
        if kind == "vertex":
            if pres is not None:
                return [VertexNode(p) for p in pres.vertices]
            return [VertexNode(p) for p in _snapped(P, _body_vertex_points(P, range(len(P._faces))))]
    if k == "face":
        P = leaf.body
        if kind == "wire":
            out = []
            for li, w in enumerate(kb_.face_wire_nodes(leaf)):
                w.tsh = ("w", _topods.body_token(P), leaf.index, li)
                out.append(w)
            return out
        if kind == "edge":
            # OCCT's explorer composes orientations: on a REVERSED face (its outward normal against its
            # surface's) each edge is met the other way round, in the loop's order
            rev = not _face_sense(leaf)
            out = []
            for lp in kb_.face_loops(leaf):
                out.extend(e.oriented(not e.fwd) for e in lp) if rev else out.extend(lp)
            return out
        if kind == "vertex":
            return [VertexNode(p) for p in _snapped(P, _body_vertex_points(P, [leaf.index]))]
        return []
    if k == "wire":
        if kind == "edge":
            return list(leaf.edges)
        if kind == "vertex":
            pts: list = []
            for e in leaf.edges:
                a, b, closed = _ends(e)
                pts.append(a)
                if not closed:
                    pts.append(b)
            return [VertexNode(p) for p in pts]
        return []
    if k == "edge":
        if kind == "vertex":
            a, b, closed = _ends(leaf)
            pts = [a] if closed else [a, b]
            if leaf.src is not None:
                pts = _snapped(leaf.src[0], pts)
            return [VertexNode(p) for p in pts]
        return []  # an edge holds no wire (OCCT's explorer finds none)
    return []


def _mark_vertices(owner: Node, vertices: list) -> list:
    """Give vertices made from an edge's / wire's end points the identity Shape.vertices() gives them (the
    corner of the body the edge was read from, at the edge's Location), so the same corner read through two
    edges is one vertex (is_same, hashing, set and dict de-duplication)"""
    if not vertices or owner is None or owner.kind not in ("edge", "wire"):
        return vertices
    edges = [owner] if owner.kind == "edge" else list(owner.edges)
    src = next((e.src for e in edges if getattr(e, "src", None) is not None), None)
    root = _topods.root_of(owner)
    for v in vertices:
        node = v.wrapped
        if src is not None:
            node.p = tuple(_snapped(src[0], [node.p])[0])
        _topods.mark_sub(owner, node, root)
    return vertices


def _snapped(P: Any, pts: list) -> list:
    """Points of a body's edges taken to the body's own corner points (edge ends meet a corner within the
    kernel's tolerance, not exactly), so every read of a corner is the same vertex"""
    corners = P._cache.get("b3d_corners")
    if corners is None:
        corners = P._cache["b3d_corners"] = [tuple(v) for v in P.vertices()]
    out = []
    for p in pts:
        best = None
        for q in corners:
            d = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2
            if best is None or d < best[0]:
                best = (d, q)
        out.append(best[1] if best is not None and best[0] <= 1e-10 else tuple(p))
    return out


def _face_sense(node: FaceNode) -> bool:
    """Do the face's loops (P._loops(), kept in its surface's sense) run as its outward normal has them:
    False for a kernel face running against its surface, whose loops OCCT's explorer meets reversed"""
    return not node.body._faces[node.index].rev


def _body_edges_traversed(P: Any) -> list[EdgeNode]:
    """A body's edges in the order a traversal of its faces' loops meets them (each once), each the way the
    last face met it (upstream's _topods_entities keeps the first place and the last orientation found);
    edges on no face loop last, as the body edge"""
    order: list[int] = []
    last: dict = {}
    loops = P._loops()
    for f in range(len(P._faces)):
        rev = not _face_sense(FaceNode(P, f))
        for lp in loops[f]:
            for ei, fwd in lp:
                if ei not in last:
                    order.append(ei)
                last[ei] = fwd != rev
    for rec in P._edges:
        if rec.index not in last:
            last[rec.index] = True
            order.append(rec.index)
    return [EdgeNode(kb_.edge_pieces(P, ei) if last[ei] else kb_._rev_pieces(P)[ei], (P, ei), last[ei])
            for ei in order]


def _body_vertex_points(P: Any, faces: Iterable[int]) -> list:
    """The corner points met traversing the given faces' loops, each edge's start then end (as the body
    edge runs)"""
    from ._bridge_curves import _body_spans  # pylint: disable=import-outside-toplevel

    pts: list = []
    loops = P._loops()
    spans = _body_spans(P, True)   # each with its ends as the body edge runs (one kernel call per body)
    for f in faces:
        for lp in loops[f]:
            for ei, _fwd in lp:
                a, b = spans[ei][4], spans[ei][5]
                pts.append(tuple(a))
                if math.dist(a, b) >= 1e-6:
                    pts.append(tuple(b))
    return pts


def _result(self: Shape, shapes: list[Shape], dim: int) -> Shape:
    """The result of an operation on self: one shape of its own kind, or a compound"""
    if not shapes:
        return Shape._zero_of(self)
    comp_cls = _cls("Compound")
    if isinstance(self, comp_cls) or len(shapes) > 1 or self._dim != dim:
        cls = self._zero_class() if isinstance(self, comp_cls) else comp_cls
        if not issubclass(cls, comp_cls):
            cls = comp_cls
        out = cls([s for s in shapes])
    else:
        out = shapes[0]
        if type(out) is not type(self) and isinstance(self, type(out)):
            out = type(self)(out.wrapped) if type(self).__init__ is Shape.__init__ else out
    self.copy_attributes_to(out, ["wrapped", "_NodeMixin__children"])
    return out


def find_same_topods(query: Node, candidates: Iterable[Node]) -> Node | None:
    """Find the candidate that is ``query``, allowing for a relocation: an exact ``is_same`` match first,
    else the first partner (same record at another Location), else None"""
    candidates = list(candidates)
    for c in candidates:
        if c is query or _topods.is_same(c, query):
            return c
    for c in candidates:
        if _topods.is_partner(c, query):
            return c
    return None


def map_ancestors(shape: Node, kind: str, ancestor_kind: str) -> dict:
    """OCCT's TopExp.MapShapesAndAncestors: {identity key: (sub-shape, [distinct ancestors holding it])},
    in traversal order"""
    out: dict = {}
    for sub in _topods_entities(shape, kind):
        out[_topods.identity_key(sub)] = (sub, [])
    for anc in _topods_entities(shape, ancestor_kind):
        for sub in _topods_entities(anc, kind):
            entry = out.get(_topods.identity_key(sub))
            if entry is None:
                continue
            if not any(_topods.is_same(a, anc) for a in entry[1]):
                entry[1].append(anc)
    return out


def topo_distance_to(other: Shape | Iterable[Shape]) -> Callable[[Shape], int | float]:
    """Return a key function that yields topological distance to ``other``.

    Distances are measured on the full topology of the shared ``topo_parent`` of
    the reference shape(s). Adjacency is by shared lower-order topology: a Face via
    a shared Edge, an Edge / Wire via a shared Vertex, a Shell / Solid via a shared
    Face, a Vertex via a shared Edge. References are 0, neighbours 1, and so on;
    unreachable shapes are ``inf``.

    Raises:
        ValueError: empty reference set, mixed shape types, unsupported
            shape type, missing ``topo_parent``, or multiple parents
    """
    sources = ShapeList([other]) if isinstance(other, Shape) else ShapeList(other)
    if not sources:
        raise ValueError("Cannot measure topological distance to an empty object")
    if not all(isinstance(shape, Shape) for shape in sources):
        raise ValueError("Topological distance requires Shape objects")
    peer_type = sources[0].shape_type
    if any(shape.shape_type != peer_type for shape in sources):
        raise ValueError("Topological distance requires shapes of the same type")
    plural_lut = {"Vertex": "vertices", "Edge": "edges", "Wire": "wires", "Face": "faces",
                  "Shell": "shells", "Solid": "solids"}
    connector_lut = {"Edge": "vertex", "Wire": "vertex", "Face": "edge", "Shell": "face", "Solid": "face"}
    if peer_type not in plural_lut:
        raise ValueError(f"Topological distance is not supported for {peer_type}")
    parents = [shape.topo_parent for shape in sources]
    if any(parent is None for parent in parents):
        raise ValueError("Topological distance requires shapes with a topo_parent")
    parent = tcast(Shape, parents[0])
    if any(not parent.is_same(candidate) for candidate in parents[1:]):
        raise ValueError("Topological distance requires a shared topo_parent")

    peers = tcast(ShapeList, getattr(parent, plural_lut[peer_type])())
    key = _topods.identity_key
    peer_lookup = {key(peer.wrapped): peer for peer in peers if not peer.is_empty}
    peer_nodes = [peer.wrapped for peer in peers if not peer.is_empty]

    def peer_of(shape: Shape) -> Shape | None:
        if shape.is_empty:
            return None
        peer = peer_lookup.get(key(shape.wrapped))
        if peer is None:
            match = find_same_topods(shape.wrapped, peer_nodes)
            if match is not None:
                peer = peer_lookup[key(match)]
        return peer

    neighbours: dict = {peer: set() for peer in peers}
    if peer_type == "Vertex":
        for _vk, (_v, edges) in map_ancestors(parent.wrapped, "vertex", "edge").items():
            for e in edges:
                ends = [peer_lookup.get(key(v)) for v in _topods_entities(e, "vertex")]
                ends = [p for p in ends if p is not None]
                for a in ends:
                    for b in ends:
                        if a is not b and a != b:
                            neighbours[a].add(b)
    else:
        kind = Shape.inverse_shape_LUT[peer_type]
        for _ck, (_c, holders) in map_ancestors(parent.wrapped, connector_lut[peer_type], kind).items():
            ps = [peer_lookup.get(key(h)) for h in holders]
            ps = [p for p in ps if p is not None]
            for a in ps:
                for b in ps:
                    if a != b:
                        neighbours[a].add(b)

    distances: dict = {}
    frontier: deque = deque()
    for source in sources:
        source_peer = peer_of(source)
        if source_peer is not None and source_peer not in distances:
            distances[source_peer] = 0
            frontier.append(source_peer)
    while frontier:
        current = frontier.popleft()
        for neighbour in neighbours.get(current, ()):
            if neighbour in distances:
                continue
            distances[neighbour] = distances[current] + 1
            frontier.append(neighbour)

    def key_f(obj: Shape) -> int | float:
        if not isinstance(obj, Shape):
            raise ValueError("Topological distance requires Shape objects")
        if obj.shape_type != peer_type:
            raise ValueError("Topological distance requires shapes of the same type")
        if obj.topo_parent is None:
            raise ValueError("Topological distance requires shapes with a topo_parent")
        if not parent.is_same(obj.topo_parent):
            raise ValueError("Topological distance requires a shared topo_parent")
        peer = peer_of(obj)
        return inf if peer is None else distances.get(peer, inf)

    return key_f


class Comparable(ABC):
    """Abstract base class that requires comparison methods"""

    # ---- Instance Methods ----

    @abstractmethod
    def __eq__(self, other: Any) -> bool: ...

    @abstractmethod
    def __lt__(self, other: Any) -> bool: ...


class SupportsLessThan(Protocol):
    """ShapeList comparison criteria"""

    def __lt__(self, other: Any) -> bool: ...


# This TypeVar allows IDEs to see the type of objects within the ShapeList
T = TypeVar("T", bound=Union[Shape, Vector])
# K = TypeVar("K", bound=Comparable)
K = TypeVar("K", bound=SupportsLessThan)


class GroupBy(Generic[T, K]):
    """Result of a ShapeList.group_by operation. Groups can be accessed by index or key"""

    # ---- Constructor ----

    def __init__(
        self,
        key_f: Callable[[T], K],
        shapelist: Iterable[T],
        *,
        reverse: bool = False,
    ):
        # can't be a dict because K may not be hashable
        self.key_to_group_index: list[tuple[K, int]] = []
        self.groups: list[ShapeList[T]] = []
        self.key_f = key_f

        def order(shape: T):
            # enums are not orderable; group them in definition order
            key = key_f(shape)
            return key.value if isinstance(key, Enum) else key

        for i, (key, shapegroup) in enumerate(
            itertools.groupby(sorted(shapelist, key=order, reverse=reverse), key=key_f)
        ):
            self.groups.append(ShapeList(shapegroup))
            self.key_to_group_index.append((key, i))

    # ---- Properties ----

    @property
    def first(self) -> ShapeList[T]:
        """First group. Raises IndexError if there are no groups."""
        return self[0]

    @property
    def last(self) -> ShapeList[T]:
        """Last group. Raises IndexError if there are no groups."""
        return self[-1]

    # ---- Instance Methods ----

    def __getitem__(self, key: int):
        return self.groups[key]

    def __iter__(self):
        return iter(self.groups)

    def __len__(self):
        return len(self.groups)

    def __repr__(self):
        return repr(ShapeList(self))

    def __str__(self):
        return pretty(self)

    def group(self, key: K):
        """Select group by key"""
        for k, i in self.key_to_group_index:
            if key == k:
                return self.groups[i]
        raise KeyError(key)

    def group_for(self, shape: T):
        """Select group by shape"""
        return self.group(self.key_f(shape))

    def _repr_pretty_(
        self, printer: RepresentationPrinter, cycle: bool = False
    ) -> None:
        """
        Render a formatted representation of the object for pretty-printing in
        interactive environments.

        Args:
            printer (PrettyPrinter): The pretty printer instance handling the output.
            cycle (bool): Indicates if a reference cycle is detected to
                prevent infinite recursion.
        """
        if cycle:
            printer.text("(...)")
        else:
            with printer.group(1, "[", "]"):
                for idx, item in enumerate(self):
                    if idx:
                        printer.text(",")
                        printer.breakable()
                    printer.pretty(item)



# The class whose property stands in for a SortBy member when the list being
# sorted is empty and so has no element to take the class from
_SORT_BY_FALLBACK_CLASS = {
    SortBy.LENGTH: "Edge",
    SortBy.RADIUS: "Edge",
    SortBy.AREA: "Face",
    SortBy.VOLUME: "Solid",
}


def _warn_sort_by_deprecated(key: SortBy, shapes: list, method: str) -> None:
    """Warn that a SortBy member is deprecated, naming the replacement for the
    class of shape in ``shapes``: the property of the same name, or for DISTANCE
    the method or key that measures from the origin. The warning is attributed
    to the caller of the caller: the user's line, when called from ``_sort_by``
    or ``_group_by``"""
    if key is SortBy.DISTANCE:
        exact = (
            "or the key lambda s: s.center().length to keep the order by each "
            "centre's distance from the origin"
        )
        if method == "sort_by":
            advice = f"use sort_by_distance((0, 0, 0)) instead, {exact}"
        else:
            advice = f"use the key Vertex(0, 0, 0).distance_to instead, {exact}"
    else:
        cls = type(shapes[0]).__name__ if shapes else _SORT_BY_FALLBACK_CLASS[key]
        advice = f"use {cls}.{key.name.lower()} instead"
    warnings.warn(
        f"SortBy.{key.name} is deprecated; {advice}.",
        DeprecationWarning,
        stacklevel=4,
    )


def _rounded_key(val, tol_digits: int):
    """A group_by key rounded to tol_digits: a number, or every number of a list or tuple of them (nested, as a
    matrix), the container kept; any other value as it is. Upstream rounds numbers only and compares a list key
    exactly, which keys computed values (an inertia matrix) apart by their last bits (a documented divergence)."""
    try:
        return round(val, tol_digits)
    except TypeError:
        pass
    if isinstance(val, (list, tuple)):
        try:
            return type(val)(_rounded_key(v, tol_digits) for v in val)
        except TypeError:
            return val
    return val


class ShapeList(list[T]):
    """Subclass of list with custom filter and sort methods appropriate to CAD"""

    build123d_type: ClassVar[str] = "ShapeList"

    # ---- Properties ----

    @property
    def first(self) -> T:
        """First element in the ShapeList"""
        return self[0]

    @property
    def last(self) -> T:
        """Last element in the ShapeList"""
        return self[-1]

    # ---- Instance Methods ----

    def __add__(self, other: Shape | Iterable[Shape]) -> ShapeList[T]:  # type: ignore
        """Return a new ShapeList that includes other"""
        if isinstance(other, (Vector, Shape)):
            return ShapeList(tcast(list[T], list(self) + [other]))
        if isinstance(other, Iterable) and all(
            isinstance(o, (Shape, Vector)) for o in other
        ):
            return ShapeList(list(self) + list(other))
        raise TypeError(f"Cannot add object of type {type(other)} to ShapeList")

    def __iadd__(self, other: Shape | Iterable[Shape]) -> Self:  # type: ignore
        """In-place addition to this ShapeList"""
        if isinstance(other, (Vector, Shape)):
            self.append(tcast(T, other))
        elif isinstance(other, Iterable) and all(
            isinstance(o, (Shape, Vector)) for o in other
        ):
            self.extend(other)
        else:
            raise TypeError(f"Cannot add object of type {type(other)} to ShapeList")
        return self

    def __and__(self, other: ShapeList) -> ShapeList[T]:
        """Intersect two ShapeLists operator &"""
        other_set = set(other)
        return ShapeList(dict.fromkeys(s for s in self if s in other_set))

    def __eq__(self, other: object) -> bool:
        """ShapeLists equality operator =="""
        return (
            set(self) == set(other)
            if isinstance(other, ShapeList)
            else NotImplemented  # type: ignore
        )

    @overload
    def __getitem__(self, key: SupportsIndex) -> T: ...

    @overload
    def __getitem__(self, key: slice) -> ShapeList[T]: ...

    def __getitem__(self, key: SupportsIndex | slice) -> T | ShapeList[T]:
        """Return slices of ShapeList as ShapeList"""
        if isinstance(key, slice):
            return ShapeList(list(self).__getitem__(key))
        return list(self).__getitem__(key)

    def __gt__(self, sort_by: Axis | SortBy = Axis.Z) -> ShapeList[T]:  # type: ignore
        """Sort operator >"""
        return self._sort_by(sort_by, reverse=False)

    def __lshift__(self, group_by: Axis | SortBy = Axis.Z) -> ShapeList[T]:
        """Group and select smallest group operator <<"""
        return self._group_by(group_by)[0]

    def __lt__(self, sort_by: Axis | SortBy = Axis.Z) -> ShapeList[T]:  # type: ignore
        """Reverse sort operator <"""
        return self._sort_by(sort_by, reverse=True)

    # Normally implementing __eq__ is enough, but ShapeList subclasses list,
    # which already implements __ne__, so we need to override it, too
    def __ne__(self, other: ShapeList) -> bool:  # type: ignore
        """ShapeLists inequality operator !="""
        return (
            set(self) != set(other) if isinstance(other, ShapeList) else NotImplemented
        )

    def __or__(self, filter_by: Axis | GeomType = Axis.Z) -> ShapeList[T]:
        """Filter by axis or geomtype operator |"""
        return self.filter_by(filter_by)

    def __rshift__(self, group_by: Axis | SortBy = Axis.Z) -> ShapeList[T]:
        """Group and select largest group operator >>"""
        return self._group_by(group_by)[-1]

    def __sub__(self, other: ShapeList) -> ShapeList[T]:
        """Differences between two ShapeLists operator -"""
        other_set = set(other)
        return ShapeList(dict.fromkeys(s for s in self if s not in other_set))

    def expand(self) -> ShapeList:
        """Expand by dissolving compounds, wires, and shells, filtering nulls.

        Returns:
            ShapeList with compounds dissolved to children, wires to edges,
            shells to faces, and nulls filtered out
        """
        expanded: ShapeList = ShapeList()
        for shape in self:
            if isinstance(shape, Vector):
                expanded.append(shape)
            elif hasattr(shape, "wrapped"):
                if isinstance(shape.wrapped, TopoDS_Compound):
                    # Recursively expand nested compounds
                    expanded.extend(ShapeList(list(shape)).expand())
                elif isinstance(shape.wrapped, TopoDS_Shell):
                    expanded.extend(shape.faces())
                elif isinstance(shape.wrapped, TopoDS_Wire):
                    expanded.extend(shape.edges())
                elif not shape.is_empty:
                    expanded.append(shape)
        return expanded

    def center(self) -> Vector:
        """The average of the center of objects within the ShapeList"""
        if not self:
            return Vector(0, 0, 0)

        total_center = sum((o.center() for o in self), Vector(0, 0, 0))
        return total_center / len(self)

    def compound(self) -> Compound:
        """Return the Compound"""
        compounds = self.compounds()
        compound_count = len(compounds)
        if compound_count != 1:
            raise ValueError(f"Expected exactly one compound, found {compound_count}")
        return compounds[0]

    def compounds(self) -> ShapeList[Compound]:
        """compounds - all the compounds in this ShapeList"""
        return ShapeList([c for shape in self for c in shape.compounds()])  # type: ignore

    def edge(self) -> Edge:
        """Return the Edge"""
        edges = self.edges()
        edge_count = len(edges)
        if edge_count != 1:
            raise ValueError(f"Expected exactly one edge, found {edge_count}")
        return edges[0]

    def edges(self) -> ShapeList[Edge]:
        """edges - all the edges in this ShapeList"""
        return ShapeList([e for shape in self for e in shape.edges()])  # type: ignore

    def face(self) -> Face:
        """Return the Face"""
        faces = self.faces()
        face_count = len(faces)
        if face_count != 1:
            raise ValueError(f"Expected exactly one face, found {face_count}")
        return faces[0]

    def faces(self) -> ShapeList[Face]:
        """faces - all the faces in this ShapeList"""
        return ShapeList([f for shape in self for f in shape.faces()])  # type: ignore

    def filter_by(
        self,
        filter_by: Callable[[T], bool] | Axis | Plane | GeomType | Convexity | property,
        reverse: bool = False,
        tolerance: float = 1e-5,
    ) -> ShapeList[T]:
        """filter by

        Either:
        - filter objects of type planar Face, Face with an axis of rotation (cylinder,
        cone, sphere, torus or surface of revolution) or linear Edge by their normal,
        axis of rotation or tangent (respectively) and sort the results by the given
        axis, or
        - filter the objects by the provided type. Note that not all types apply to all
        objects.

        Args:
            filter_by (Callable[[T], bool] | Axis | Plane | GeomType | Convexity):
                function, axis, plane, geom type or convexity to filter and possibly
                sort by. Filtering by a plane returns faces/edges parallel to that
                plane. Filtering by a convexity classifies each object relative to
                the shape it was selected from.
            reverse (bool, optional): invert the geom type filter. Defaults to False.
            tolerance (float, optional): maximum deviation from axis. Defaults to 1e-5.

        Raises:
            ValueError: Invalid filter_by type

        Returns:
            ShapeList: filtered list of objects
        """

        # could be moved out maybe?
        def _shape_axis(shape: Shape):
            if isinstance(shape.wrapped, TopoDS_Face):
                if shape.geom_type == GeomType.PLANE:
                    return Axis(shape.center(), shape.normal_at())
                return getattr(shape, "axis_of_rotation", None)
            if isinstance(shape.wrapped, TopoDS_Edge) and shape.geom_type == GeomType.LINE:
                return Axis(shape.position_at(0), shape.tangent_at(0))
            return None

        def axis_parallel_predicate(axis: Axis, tolerance: float):
            def pred(shape: Shape):
                shape_axis = _shape_axis(shape)
                if shape_axis is None:
                    return False
                return axis.is_parallel(shape_axis, tolerance)

            return pred

        def plane_parallel_predicate(plane: Plane, tolerance: float):
            plane_axis = Axis(plane.origin, plane.z_dir)

            def pred(shape: Shape):
                if isinstance(shape.wrapped, TopoDS_Face):
                    if shape.geom_type != GeomType.PLANE:
                        return False
                    return plane_axis.is_parallel(
                        Axis(shape.center(), shape.normal_at()), tolerance
                    )
                if isinstance(shape.wrapped, TopoDS_Wire):
                    return all(pred(e) for e in shape.edges())
                if isinstance(shape.wrapped, TopoDS_Edge):
                    # every pole of the edge's exact NURBS form within the tolerance of one plane
                    # parallel to the given one: the curve lies in its poles' hull, so this holds for
                    # every point of it, not only samples (OCCT's IsPlanar reads the poles too)
                    from build123d._exchange_2d import edge_pieces, nurbs_parts, to_nurbs

                    z = plane.z_dir
                    heights = [
                        z.X * q[0] + z.Y * q[1] + z.Z * q[2]
                        for pc in edge_pieces(shape)
                        for q in nurbs_parts(to_nurbs(pc))[1]
                    ]
                    return bool(heights) and all(abs(h - heights[0]) <= tolerance for h in heights)
                return False

            return pred

        # convert input to callable predicate
        if callable(filter_by):
            predicate = filter_by
        elif isinstance(filter_by, property):

            def predicate(obj):
                return filter_by.__get__(obj)  # pylint: disable=unnecessary-dunder-call

        elif isinstance(filter_by, Axis):
            predicate = axis_parallel_predicate(filter_by, tolerance=tolerance)
        elif isinstance(filter_by, Plane):
            predicate = plane_parallel_predicate(filter_by, tolerance=tolerance)
        elif isinstance(filter_by, GeomType):

            def predicate(obj):
                return obj.geom_type == filter_by

        elif isinstance(filter_by, Convexity):

            def predicate(obj):
                return obj.convexity == filter_by

        else:
            raise ValueError(f"Unsupported filter_by predicate: {filter_by}")

        # final predicate is negated if `reverse=True`
        if reverse:

            def actual_predicate(shape):
                return not predicate(shape)

        else:
            actual_predicate = predicate

        return ShapeList(filter(actual_predicate, self))

    def filter_by_position(
        self,
        axis: Axis,
        minimum: float,
        maximum: float,
        inclusive: tuple[bool, bool] = (True, True),
    ) -> ShapeList[T]:
        """filter by position

        Filter and sort objects by the position of their centers along given axis.
        min and max values can be inclusive or exclusive depending on the inclusive tuple.

        Args:
            axis (Axis): axis to sort by
            minimum (float): minimum value
            maximum (float): maximum value
            inclusive (tuple[bool, bool], optional): include min,max values.
                Defaults to (True, True).

        Returns:
            ShapeList: filtered object list
        """
        if inclusive == (True, True):
            objects = filter(
                lambda o: minimum
                <= Plane(axis).to_local_coords(o).center().Z
                <= maximum,
                self,
            )
        elif inclusive == (True, False):
            objects = filter(
                lambda o: minimum
                <= Plane(axis).to_local_coords(o).center().Z
                < maximum,
                self,
            )
        elif inclusive == (False, True):
            objects = filter(
                lambda o: minimum
                < Plane(axis).to_local_coords(o).center().Z
                <= maximum,
                self,
            )
        else:  # inclusive == (False, False):
            objects = filter(
                lambda o: minimum < Plane(axis).to_local_coords(o).center().Z < maximum,
                self,
            )

        return ShapeList(objects).sort_by(axis)

    def filter_by_value(
        self,
        measure: property | Callable[[T], Any],
        value: Any,
        tolerance: float = TOLERANCE,
        reverse: bool = False,
    ) -> ShapeList[T]:
        """filter by value

        Keep the objects whose measure is within ``tolerance`` of ``value``, such as
        the edges of a given length or the faces of a given radius. When the measure
        and ``value`` are both real numbers, an object is kept if
        ``abs(measure - value) <= tolerance``; otherwise, as for a ``GeomType`` or a
        ``Convexity``, if the measure equals ``value``. An object whose measure is
        ``None``, like the radius of a planar face, never matches, so
        ``reverse=True`` keeps it.

        Args:
            measure (property | Callable[[T], Any]): a property of the shape class,
                such as ``Edge.length`` or ``Face.radius``, or a function of one object.
            value (Any): the value to select
            tolerance (float, optional): maximum absolute difference between a numeric
                measure and value. Defaults to TOLERANCE.
            reverse (bool, optional): keep the objects that don't match instead.
                Defaults to False.

        Raises:
            ValueError: Unsupported measure

        Returns:
            ShapeList: filtered list of objects
        """
        if not isinstance(measure, property) and not callable(measure):
            raise ValueError(f"Unsupported filter_by_value measure: {measure}")

        def matches(obj: T) -> bool:
            measured = (
                measure.__get__(obj)  # pylint: disable=unnecessary-dunder-call
                if isinstance(measure, property)
                else measure(obj)
            )
            if measured is None:
                return False
            if isinstance(measured, (int, float)) and isinstance(value, (int, float)):
                return abs(measured - value) <= tolerance
            return measured == value

        return ShapeList(obj for obj in self if matches(obj) != reverse)

    def group_by(
        self,
        group_by: Callable[[T], K] | Axis | Edge | Wire | SortBy | property = Axis.Z,
        reverse: bool = False,
        tol_digits: int = 6,
    ) -> GroupBy[T, K]:
        """group by

        Group objects by provided criteria and then sort the groups according to the criteria.
        Note that not all group_by criteria apply to all objects. Grouping by
        ``Convexity`` classifies each object relative to the shape it was selected
        from, with the groups in the enum's definition order.

        Args:
            group_by (Callable | Axis | Edge | Wire | SortBy | property, optional):
                group and sort criteria, or the ``Convexity`` enum itself.
                ``SortBy`` is deprecated; pass the property instead.
                Defaults to Axis.Z.
            reverse (bool, optional): flip order of sort. Defaults to False.
            tol_digits (int, optional): Tolerance for building the group keys by
                round(key, tol_digits)

        Returns:
            GroupBy[T, K]: sorted groups of ShapeLists
        """
        return self._group_by(group_by, reverse, tol_digits)

    def _group_by(
        self,
        group_by: Callable[[T], K] | Axis | Edge | Wire | SortBy | property = Axis.Z,
        reverse: bool = False,
        tol_digits: int = 6,
    ) -> GroupBy[T, K]:
        """group_by, called directly by the public method and the operators so
        a deprecation warning raised here points at the user's line either way"""

        if isinstance(group_by, type):
            # the enum itself, checked first because a class is also callable
            if group_by is not Convexity:
                raise ValueError(f"Unsupported group_by function: {group_by}")

            def key_f(obj):
                return obj.convexity

        elif isinstance(group_by, Axis):
            if group_by.wrapped is None:
                raise ValueError("Cannot group by an empty axis")
            assert group_by.location is not None
            axis_as_location = group_by.location.inverse()

            def key_f(obj):
                return round(
                    (axis_as_location * Location(obj.center())).position.Z,
                    tol_digits,
                )

        elif not group_by:
            raise ValueError("Cannot group by an empty object")

        elif hasattr(group_by, "wrapped") and isinstance(
            group_by.wrapped, (TopoDS_Edge, TopoDS_Wire)
        ):

            def key_f(obj):
                pnt1, _pnt2 = group_by.closest_points(obj.center())
                return round(group_by.param_at_point(pnt1), tol_digits)

        elif isinstance(group_by, SortBy):
            _warn_sort_by_deprecated(group_by, self, "group_by")
            if group_by == SortBy.LENGTH:

                def key_f(obj):
                    return round(obj.length, tol_digits)

            elif group_by == SortBy.RADIUS:

                def key_f(obj):
                    return round(obj.radius, tol_digits)

            elif group_by == SortBy.DISTANCE:

                def key_f(obj):
                    return round(obj.center().length, tol_digits)

            elif group_by == SortBy.AREA:

                def key_f(obj):
                    return round(obj.area, tol_digits)

            elif group_by == SortBy.VOLUME:

                def key_f(obj):
                    return round(obj.volume, tol_digits)

        elif callable(group_by):

            def key_f(obj):
                return _rounded_key(group_by(obj), tol_digits)

        elif isinstance(group_by, property):

            def key_f(obj):
                return _rounded_key(group_by.__get__(obj), tol_digits)  # pylint: disable=unnecessary-dunder-call

        else:
            raise ValueError(f"Unsupported group_by function: {group_by}")

        # pylint: disable=possibly-used-before-assignment
        return GroupBy(key_f, self, reverse=reverse)

    def shell(self) -> Shell:
        """Return the Shell"""
        shells = self.shells()
        shell_count = len(shells)
        if shell_count != 1:
            raise ValueError(f"Expected exactly one shell, found {shell_count}")
        return shells[0]

    def shells(self) -> ShapeList[Shell]:
        """shells - all the shells in this ShapeList"""
        return ShapeList([s for shape in self for s in shape.shells()])  # type: ignore

    def solid(self) -> Solid:
        """Return the Solid"""
        solids = self.solids()
        solid_count = len(solids)
        if solid_count != 1:
            raise ValueError(f"Expected exactly one solid, found {solid_count}")
        return solids[0]

    def solids(self) -> ShapeList[Solid]:
        """solids - all the solids in this ShapeList"""
        return ShapeList([s for shape in self for s in shape.solids()])  # type: ignore

    def sort_by(
        self,
        sort_by: Callable[[T], K] | Axis | Edge | Wire | SortBy | property = Axis.Z,
        reverse: bool = False,
    ) -> ShapeList[T]:
        """sort by

        Sort objects by provided criteria. Note that not all sort_by criteria apply to all
        objects.

        Args:
            sort_by (Callable | Axis | Edge | Wire | SortBy | property, optional):
                sort criteria. ``SortBy`` is deprecated; pass the property
                instead. Defaults to Axis.Z.
            reverse (bool, optional): flip order of sort. Defaults to False.

        Raises:
            ValueError: Cannot sort by an empty axis
            ValueError: Cannot sort by an empty object
            ValueError: Invalid sort_by criteria provided

        Returns:
            ShapeList: sorted list of objects
        """
        return self._sort_by(sort_by, reverse)

    def _sort_by(
        self,
        sort_by: Callable[[T], K] | Axis | Edge | Wire | SortBy | property,
        reverse: bool,
    ) -> ShapeList[T]:
        """sort_by, called directly by the public method and the operators so
        a deprecation warning raised here points at the user's line either way"""

        if callable(sort_by):
            # If a callable is provided, use it directly as the key
            objects = sorted(self, key=sort_by, reverse=reverse)

        elif isinstance(sort_by, property):
            objects = sorted(self, key=sort_by.__get__, reverse=reverse)

        elif isinstance(sort_by, Axis):
            if sort_by.wrapped is None:
                raise ValueError("Cannot sort by an empty axis")
            assert sort_by.location is not None
            axis_as_location = sort_by.location.inverse()
            objects = sorted(
                self,
                key=lambda o: tcast(
                    Location, (axis_as_location * Location(o.center()))
                ).position.Z,
                reverse=reverse,
            )
        elif not sort_by:
            raise ValueError("Cannot sort by an empty object")
        elif hasattr(sort_by, "wrapped") and isinstance(
            sort_by.wrapped, (TopoDS_Edge, TopoDS_Wire)
        ):

            def u_of_closest_center(obj) -> float:
                """u-value of closest point between object center and sort_by"""
                assert not isinstance(sort_by, SortBy)
                pnt1, _pnt2 = sort_by.closest_points(obj.center())
                return sort_by.param_at_point(pnt1)

            # pylint: disable=unnecessary-lambda
            objects = sorted(
                self, key=lambda o: u_of_closest_center(o), reverse=reverse
            )

        elif isinstance(sort_by, SortBy):
            _warn_sort_by_deprecated(sort_by, self, "sort_by")
            if sort_by == SortBy.LENGTH:
                objects = sorted(
                    self,
                    key=lambda obj: obj.length,
                    reverse=reverse,
                )
            elif sort_by == SortBy.RADIUS:
                with_radius = [obj for obj in self if hasattr(obj, "radius")]
                objects = sorted(
                    with_radius,
                    key=lambda obj: obj.radius,  # type: ignore
                    reverse=reverse,
                )
            elif sort_by == SortBy.DISTANCE:
                objects = sorted(
                    self,
                    key=lambda obj: obj.center().length,
                    reverse=reverse,
                )
            elif sort_by == SortBy.AREA:
                with_area = [obj for obj in self if hasattr(obj, "area")]
                objects = sorted(
                    with_area,
                    key=lambda obj: obj.area,  # type: ignore
                    reverse=reverse,
                )
            elif sort_by == SortBy.VOLUME:
                with_volume = [obj for obj in self if hasattr(obj, "volume")]
                objects = sorted(
                    with_volume,
                    key=lambda obj: obj.volume,  # type: ignore
                    reverse=reverse,
                )
        else:
            raise ValueError("Invalid sort_by criteria provided")

        return ShapeList(objects)  # pylint: disable=possibly-used-before-assignment

    def sort_by_distance(
        self, other: Shape | VectorLike, reverse: bool = False
    ) -> ShapeList[T]:
        """Sort by distance

        Sort by minimal distance between objects and other

        Args:
            other (Union[Shape,VectorLike]): reference object
            reverse (bool, optional): flip order of sort. Defaults to False.

        Returns:
            ShapeList: Sorted shapes
        """
        distances = sorted(
            [(obj.distance_to(other), obj) for obj in self],  # type: ignore
            key=lambda obj: obj[0],
            reverse=reverse,
        )
        return ShapeList([obj[1] for obj in distances])

    def vertex(self) -> Vertex:
        """Return the Vertex"""
        vertices = self.vertices()
        vertex_count = len(vertices)
        if vertex_count != 1:
            raise ValueError(f"Expected exactly one vertex, found {vertex_count}")
        return vertices[0]

    def vertices(self) -> ShapeList[Vertex]:
        """vertices - all the vertices in this ShapeList"""
        return ShapeList([v for shape in self for v in shape.vertices()])  # type: ignore

    def wire(self) -> Wire:
        """Return the Wire"""
        wires = self.wires()
        wire_count = len(wires)
        if wire_count != 1:
            raise ValueError(f"Expected exactly one wire, found {wire_count}")
        return wires[0]

    def wires(self) -> ShapeList[Wire]:
        """wires - all the wires in this ShapeList"""
        return ShapeList([w for shape in self for w in shape.wires()])  # type: ignore


class Joint(ABC):
    """Joint

    Abstract Base Joint class - used to join two components together

    A joint made without a part is free: it has a location of its own and no
    parent until it is bound to a part, by assigning it into the part's
    ``joints`` under its label or by adding it to the part with ``+``. A free
    joint can be placed with ``*`` like a shape: ``Pos(0, 0, 5) * joint`` is a
    moved copy and ``GridLocations(...) * joint`` is one copy per location,
    labelled ``label0``, ``label1``, ...

    Args:
        label (str, optional): user assigned label. A free joint takes the key
            it is assigned to. Defaults to None.
        parent (BuildPart | BuildSheet | Solid | Compound, optional): object the joint is
            bound to. Defaults to None, a free joint.

    Attributes:
        label (str): user assigned label
        parent (Shape | None): object joint is bound to, None for a free joint
        connected_to (Joint): joint that is connect to this joint

    """

    relative_axis: Axis
    relative_location: Location

    # ---- Constructor ----

    def __init__(
        self,
        label: str | None = None,
        parent: BuildPart | BuildSheet | Solid | Compound | None = None,
    ):
        self.label = "" if label is None else label
        self.parent = parent
        self.connected_to: Joint | None = None

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Copy the joint's own state only. ``parent`` and ``connected_to`` refer
        to shapes outside the joint and are carried by reference; whoever copies
        a shape rebinds ``parent`` to the copy."""
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            if key in ("parent", "connected_to"):
                setattr(result, key, value)
            else:
                setattr(result, key, copy.deepcopy(value, memo))
        return result

    @staticmethod
    def _frame_of(owner: BuildPart | BuildSheet | Solid | Compound | None) -> Location:
        """The frame a joint on ``owner`` is stored relative to: a shape's location,
        or the identity for a builder, which constructs in its own frame and places
        its joints with the part on exit, for a free joint, and for an empty shape,
        which has no location of its own"""
        if isinstance(owner, Shape) and not owner.is_empty:
            return owner.location
        return Location()

    def _move(self, location: Location) -> None:
        """Move the joint by ``location`` within its frame. Joints with a reference
        direction or plane rotate it along with the axis."""
        if hasattr(self, "relative_location"):
            self.relative_location = location * self.relative_location
        elif hasattr(self, "relative_axis"):
            self.relative_axis = self.relative_axis.located(location)
        else:  # pragma: no cover - all current concrete joints use one representation
            raise TypeError(f"Unsupported joint type {type(self).__name__}")

    @staticmethod
    def _rotated_direction(direction: Vector, location: Location) -> Vector:
        """``direction`` turned by the rotation of ``location``"""
        return (location * Location(direction)).position - location.position

    def _reparent(
        self, parent: BuildPart | BuildSheet | Solid | Compound | None
    ) -> None:
        """Bind this joint to a new parent, or free it with None, without changing
        its location."""
        self._move(Joint._frame_of(parent).inverse() * Joint._frame_of(self.parent))
        self.parent = parent

    @staticmethod
    def _transformed_location(location: Location, transformation: gp_Trsf) -> Location:
        """``location`` under a kernel transformation. The origin is transformed as
        a point and the X and Z directions as directions, with Y recomputed to keep
        the frame right-handed, as ``Location.mirror`` does for a reflection."""
        plane = Plane(location)
        return Location(
            Plane(
                origin=Vector(plane.origin.to_pnt().Transformed(transformation)),
                x_dir=Vector(plane.x_dir.to_dir().Transformed(transformation)),
                z_dir=Vector(plane.z_dir.to_dir().Transformed(transformation)),
            )
        )

    @staticmethod
    def _transformed_direction(
        direction: Vector, transformation: gp_Trsf, frame: Location
    ) -> Vector:
        """A direction given in ``frame`` under a kernel transformation applied in
        world coordinates, returned in ``frame`` again"""
        world = (frame * Location(direction)).position - frame.position
        transformed = Vector(world.to_dir().Transformed(transformation))
        inverse = frame.inverse()
        return (inverse * Location(transformed)).position - inverse.position

    def _transform(self, transformation: gp_Trsf) -> None:
        """Apply the kernel transformation its part's geometry was given to the
        joint, in world coordinates; the part's frame is unchanged by it"""
        frame = Joint._frame_of(self.parent)
        if hasattr(self, "relative_location"):
            world = frame * self.relative_location
            self.relative_location = frame.inverse() * Joint._transformed_location(
                world, transformation
            )
        elif hasattr(self, "relative_axis"):
            world_axis = self.relative_axis.located(frame)
            self.relative_axis = Axis(
                Vector(world_axis.position.to_pnt().Transformed(transformation)),
                Vector(world_axis.direction.to_dir().Transformed(transformation)),
            ).located(frame.inverse())
        else:  # pragma: no cover - all current concrete joints use one representation
            raise TypeError(f"Unsupported joint type {type(self).__name__}")

    def _reference_size(self) -> float:
        """A size to draw the symbol at: the diagonal of the parent's bounding box,
        or of the part under construction for a builder, or a nominal 10 for a
        free joint"""
        shape = self.parent if isinstance(self.parent, Shape) else None
        if shape is None:
            shape = getattr(self.parent, "_obj", None)
        if isinstance(shape, Shape) and not shape.is_empty:
            return shape.bounding_box(optimal=False).diagonal
        return 10.0

    # ---- Properties ----

    @property
    def location(self) -> Location:
        """Location of joint"""
        frame = Joint._frame_of(self.parent)
        if hasattr(self, "relative_location"):
            return frame * self.relative_location
        return frame * self.relative_axis.location

    @property
    @abstractmethod
    def symbol(self) -> Compound:
        """A CAD object positioned in global space to illustrate the joint"""

    # ---- Instance Methods ----

    @abstractmethod
    def attach(self, *args, **kwargs):
        """All derived classes must provide an attach method"""

    @deprecated("Joint.connect_to is deprecated; use attach instead.")
    def connect_to(self, *args, **kwargs):
        """Attach another joint's part to this one

        .. deprecated::
            Use :meth:`attach`, which reads the way it behaves: this joint's
            part stays where it is and the other joint's part is moved.
        """
        return self.attach(*args, **kwargs)

    @abstractmethod
    def relative_to(self, *args, **kwargs) -> Location:
        """Return relative location to another joint"""

    def moved(self, loc: Location | Plane) -> Self:
        """A copy of this free joint moved by ``loc``

        Raises:
            ValueError: the joint is bound to a part
        """
        if self.parent is not None:
            raise ValueError(
                f"Joint '{self.label}' is bound to a part and cannot be moved; "
                "make a free joint at its location instead"
            )
        result = copy.deepcopy(self)
        result._move(loc if isinstance(loc, Location) else Location(loc))
        return result

    @overload
    def __rmul__(self, other: Location | Plane) -> Self: ...
    @overload
    def __rmul__(self, other: Iterable[Location | Plane]) -> list[Self]: ...
    def __rmul__(self, other):
        """Place a free joint with ``*``: a moved copy for a Location or Plane, or
        one per item of an iterable of them, labelled label0, label1, ..."""
        placed = apply_location_like(self, other)
        if isinstance(placed, list) and len(placed) > 1 and self.label:
            for index, joint in enumerate(placed):
                joint.label = f"{self.label}{index}"
        return placed

    def _attach(self, other: Joint, **kwargs):  # pragma: no cover
        """Attach other to this joint by repositioning other's part"""

        if not isinstance(other, Joint):
            raise TypeError(f"other must of type Joint not {type(other)}")
        if self.parent is None or other.parent is None:
            raise ValueError(
                "A free joint cannot be connected; bind it to a part first"
            )
        relative_location = self.relative_to(other, **kwargs)
        other.parent.locate(
            tcast(Location, Joint._frame_of(self.parent) * relative_location)
        )
        self.connected_to = other


class JointDict(dict[str, Joint]):
    """The joints bound to a part or builder, by label

    Assigning a joint attaches it: the joint takes the key as its label and is
    bound to the owner where it is, so ``part.joints["x"] = joint`` binds a free
    joint to the part, or moves a joint across from another part, without
    changing its location in the world. Deleting a joint frees it where it is,
    as does assigning another joint under its label. ``update`` and ``|=`` take
    a mapping of label to joint, or an iterable of joints each under its own
    label, as ``locations * joint`` produces: ``part.joints |= locations * joint``.

    Args:
        owner (BuildPart | BuildSheet | Solid | Compound): the part or builder the joints are on
        joints (Mapping[str, Joint] | Iterable[Joint], optional): joints to
            attach. Defaults to None.
    """

    def __init__(
        self,
        owner: BuildPart | BuildSheet | Solid | Compound,
        joints: Mapping[str, Joint] | Iterable[Joint] | None = None,
    ):
        super().__init__()
        self.owner = owner
        if joints:
            self.update(joints)

    @classmethod
    def _adopt(cls, owner: Solid | Compound) -> None:
        """Rebind the joints ``owner`` holds to it: a copy has taken the place of
        their previous parent, so they are rebound without being moved"""
        joints = owner.joints
        if not isinstance(joints, JointDict):
            joints = cls._restore(owner, joints)
            setattr(owner, "joints", joints)
        joints.owner = owner
        for joint in joints.values():
            joint.parent = owner

    @staticmethod
    def _restore(owner: Any, joints: Mapping[str, Joint]) -> JointDict:
        """A JointDict holding ``joints`` as they are, without attaching them"""
        result = JointDict(owner)
        for label, joint in joints.items():
            dict.__setitem__(result, label, joint)
        return result

    def __reduce__(self):
        return (JointDict._restore, (self.owner, dict(self)))

    def __deepcopy__(self, memo: dict[int, Any]) -> JointDict:
        result = JointDict(self.owner)
        memo[id(self)] = result
        for label, joint in self.items():
            dict.__setitem__(result, label, copy.deepcopy(joint, memo))
        return result

    def __setitem__(self, label: str, joint: Joint) -> None:
        if not isinstance(joint, Joint):
            raise TypeError(f"joints hold Joint objects, not {type(joint).__name__}")
        joint.label = label
        if joint.parent is not self.owner:
            # a joint moving across from another part leaves that part's joints
            previous = getattr(joint.parent, "joints", None)
            if isinstance(previous, JointDict):
                for old_label, old_joint in list(previous.items()):
                    if old_joint is joint:
                        dict.__delitem__(previous, old_label)
            joint._reparent(self.owner)
        displaced = dict.get(self, label)
        if displaced is not None and displaced is not joint:
            displaced._reparent(None)
        super().__setitem__(label, joint)

    def __delitem__(self, label: str) -> None:
        joint = self[label]
        super().__delitem__(label)
        joint._reparent(None)

    def __ior__(self, other):  # type: ignore[override, misc]
        self.update(other)
        return self

    def update(self, other=(), /, **kwargs) -> None:  # type: ignore[override]
        """Attach joints from a mapping of label to joint, an iterable of
        (label, joint) pairs, or an iterable of labelled joints

        Raises:
            ValueError: a joint in an iterable has no label, or two share one
        """
        items = list(other.items()) if isinstance(other, Mapping) else list(other)
        if items and all(isinstance(item, Joint) for item in items):
            joints = [tcast(Joint, item) for item in items]
            labels = [joint.label for joint in joints]
            if not all(labels):
                raise ValueError("A joint added to a part needs a label")
            if len(set(labels)) != len(labels):
                raise ValueError(f"Joint labels must be unique, got {labels}")
            items = list(zip(labels, joints))
        for label, joint in dict(items, **kwargs).items():
            self[label] = joint

    def setdefault(  # type: ignore[override]
        self, label: str, default: Joint | None = None
    ) -> Joint:
        if label not in self:
            if default is None:
                raise TypeError("a Joint is required")
            self[label] = default
        return self[label]

    def pop(self, label: str, *default: Joint) -> Joint:  # type: ignore[override]
        if label in self:
            joint = self[label]
            del self[label]
            return joint
        if default:
            return default[0]
        raise KeyError(label)

    def popitem(self) -> tuple[str, Joint]:
        label, joint = super().popitem()
        joint._reparent(None)
        return label, joint

    def clear(self) -> None:
        for joint in self.values():
            joint._reparent(None)
        super().clear()


class SkipClean:
    """Skip clean context for use in operator driven code where clean=False wouldn't work"""

    clean = True
    # ---- Instance Methods ----

    def __enter__(self):
        SkipClean.clean = False

    def __exit__(self, exception_type, exception_value, traceback):
        SkipClean.clean = True


def __getattr__(name: str):
    """Upstream helpers the faber backend has not ported: importable, refused when used"""
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _bridge

    return _bridge.missing(f"{__name__}.{name}")

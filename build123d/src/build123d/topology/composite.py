"""
build123d topology

name: composite.py
by:   Gumyr (upstream); faber backend rewrite of the kernel-facing parts

desc:
    Compound and its typed forms Curve (1D), Sketch (2D) and Part (3D). A compound holds a tuple of nodes;
    as an assembly it also has anytree children, and its node is rebuilt from theirs at its own Location
    (upstream 0.14.0's semantics, on topology/_topods.py's TopoDS bookkeeping).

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
from collections.abc import Iterable, Iterator, Sequence
from itertools import combinations
from typing import ClassVar

from anytree import PreOrderIter
from typing_extensions import Self, deprecated

from build123d._knodes import CompoundNode, Node
from build123d.build_enums import CenterOf, Select, Unit
from build123d.geometry import Axis, Color, Location, Plane, Vector, VectorLike, logger

from . import _bridge as kb_
from . import _topods
from .history import ShapeHistory
from .one_d import Edge, Mixin1D, Wire
from .shape_core import (
    _CLS,
    Joint,
    JointDict,
    Shape,
    ShapeList,
    _leaves,
    _make_topods_compound_from_shapes,
    _shape_of,
    topods_dim,
    unwrapped_shapetype,
)
from .three_d import Mixin3D, Solid
from .two_d import Face, Shell
from .zero_d import Vertex


class Compound(Mixin3D):
    """A Compound in build123d is a topological entity representing a collection of
    geometric shapes grouped together within a single structure. With children, it is an
    assembly: its geometry is its children's, placed at its location."""

    order = 4.0
    build123d_type: ClassVar[str] = "Compound"

    # ---- Constructor ----

    def __init__(
        self,
        obj: Node | Iterable[Shape] | None = None,
        label: str = "",
        color: Color | None = None,
        material=None,
        joints: dict[str, Joint] | None = None,
        parent: Compound | None = None,
        children: Sequence[Shape] | None = None,
    ):
        if isinstance(obj, Shape):
            node = obj.wrapped if obj.wrapped.kind == "compound" else CompoundNode([obj.wrapped])
        elif isinstance(obj, Node):
            node = obj  # a Part / Compound may wrap a bare solid, as upstream's may a TopoDS_Solid
        elif isinstance(obj, Iterable):
            # empty shapes add nothing, so a compound of only those is empty
            node = _make_topods_compound_from_shapes(
                [s.wrapped for s in obj if s is not None and not s.is_empty]
            )
        else:
            node = obj
        super().__init__(obj=node, label=label, color=color, parent=parent)
        self.material = material
        self.joints = JointDict(self, joints)
        self.children = [] if children is None else children

    @property
    def joints(self):
        return self._joints

    @joints.setter
    def joints(self, value):
        self._joints = value if isinstance(value, JointDict) else JointDict(self, value or {})

    # ---- Properties ----

    @property
    def _dim(self) -> int | None:
        """The dimension of the shapes within the Compound - None if inconsistent"""
        if self.is_empty:
            return None
        return topods_dim(self.wrapped)

    @property
    def volume(self) -> float:
        """volume - the volume of this Compound (its solids and closed shells, summed)"""
        return sum(i.volume for i in [*self.get_type(Solid), *self.get_type(Shell)])

    def mass(self, mass_unit: Unit = Unit.G, length_unit: Unit = Unit.MM) -> float:
        """mass - the mass of this Compound

        An assembly is summed over its children so each one contributes its own
        material; Shape.material walks up the tree for children that don't
        declare one. A Compound with no children is summed over its topology
        instead, where the sub-shapes are not build123d objects and can only
        take this Compound's material.
        """
        if self.children:
            return sum(child.mass(mass_unit, length_unit) for child in self.children)
        masses = []
        for s in [*self.get_type(Solid), *self.get_type(Shell)]:
            s._material = self.material
            masses.append(s.mass(mass_unit, length_unit))
        return sum(masses)

    # ---- Class Methods ----

    @classmethod
    def extrude(cls, obj: Shell, direction: VectorLike) -> Compound:
        """Extrude a Shell into a Compound (each face into a solid)"""
        return Compound([Solid.extrude(f, direction) for f in obj.faces()])

    @classmethod
    def make_text(cls, *args, **kwargs):
        """Text that optionally follows a path (upstream's; build123d._text_outline)"""
        from build123d._text_outline import make_text  # pylint: disable=import-outside-toplevel

        return make_text(cls, *args, **kwargs)

    @staticmethod
    def resolve_font(*args, **kwargs):
        """Resolve a requested font to its name, path and system font (upstream's)"""
        from build123d._text_outline import resolve_font  # pylint: disable=import-outside-toplevel

        return resolve_font(*args, **kwargs)

    @classmethod
    def make_triad(cls, axes_scale: float) -> Compound:
        """The coordinate system triad (X, Y, Z axes with arrow heads; the axis letters need text)"""
        x_axis = Edge.make_line((0, 0, 0), (axes_scale, 0, 0))
        y_axis = Edge.make_line((0, 0, 0), (0, axes_scale, 0))
        z_axis = Edge.make_line((0, 0, 0), (0, 0, axes_scale))
        arrow_arc = Edge.make_spline(
            [(0, 0, 0), (-axes_scale / 20, axes_scale / 30, 0)],
            [(-1, 0, 0), (-1, 1.5, 0)],
        )
        arrow = Wire([arrow_arc, copy.copy(arrow_arc).mirror(Plane.XZ)])
        labels: list = []
        try:
            for txt, rot, at, align in (("X", None, x_axis @ 1, None), ("Y", 90, y_axis @ 1, None),
                                        ("Z", None, z_axis @ 1, None)):
                labels += Compound.make_text(txt, axes_scale / 4, "singleline").move(Location(at)).edges()
        except NotImplementedError:
            labels = []
        return Curve(
            [
                x_axis,
                y_axis,
                z_axis,
                arrow.moved(Location(x_axis @ 1)),
                arrow.rotate(Axis.Z, 90).moved(Location(y_axis @ 1)),
                arrow.rotate(Axis.Y, -90).moved(Location(z_axis @ 1)),
                *labels,
            ]
        )

    # ---- Instance Methods ----

    # _joint_operands / _with_joints: Mixin3D's (a copy of self with copies of the joints bound to it)

    def __add__(self, other):
        """Combine other to self `+` operator; joints among other are bound to the result"""
        joints, other = self._joint_operands(other)
        if self._dim == 1:
            curve = Curve() if self.is_empty else Curve(self.wrapped)
            sum1d = Mixin1D.__add__(curve, other)
            if isinstance(sum1d, Edge):
                result1d = Curve([sum1d])._made_by(sum1d._history)
            else:
                result1d = sum1d
            self.copy_attributes_to(result1d, ["wrapped", "_NodeMixin__children"])
            if joints and not isinstance(result1d, Compound):
                raise TypeError("Joints cannot be added to a Wire")
            return result1d._with_joints(joints) if joints else result1d

        summands: ShapeList[Shape] = ShapeList(Shape._operands(other))
        if not summands:
            return self._with_joints(joints) if joints else self

        brought = summands
        summands = ShapeList(s for s in self.get_top_level_shapes() + summands if s is not None)
        if len(summands) <= 1:
            result: Shape = Shape.make_composite(summands[0:1], self._dim)
        else:
            self.copy_attributes_to(summands[0], ["wrapped", "_NodeMixin__children"])
            result = self._bool_op(summands[:1], summands[1:], "fuse")
            if result._history is not None:
                result._history = result._history.with_inputs(
                    (s.wrapped for s in self.get_top_level_shapes()),
                    (s.wrapped for s in brought),
                )
            if not isinstance(result, Compound):
                result = Shape.make_composite([result], self._dim)

        self.copy_attributes_to(result, ["wrapped", "_NodeMixin__children"])
        return result._with_joints(joints) if joints else result

    def __and__(self, other) -> Compound:
        """Intersect other to self `&` operator"""
        intersection = Shape.__and__(self, other)
        if not isinstance(intersection, Compound):
            intersection = Shape.make_composite([intersection])
        self.copy_attributes_to(intersection, ["wrapped", "_NodeMixin__children"])
        return intersection

    def __bool__(self) -> bool:
        return not self.is_empty

    def __iter__(self) -> Iterator[Shape]:
        """Iterate over the direct members"""
        if self.is_empty:
            return
        from .shape_core import _child_nodes

        for n in _child_nodes(self.wrapped):
            yield Compound.cast(n)

    def __len__(self) -> int:
        """Return the number of direct members"""
        if self.is_empty:
            return 0
        from .shape_core import _child_nodes

        return len(_child_nodes(self.wrapped))

    def __repr__(self):
        if hasattr(self, "label") and hasattr(self, "children"):
            return (
                f"{self.__class__.__name__} at {id(self):#x}, label({self.label}), "
                + f"#children({len(self.children)})"
            )
        return f"{self.__class__.__name__} at {id(self):#x}"

    def __sub__(self, other) -> Compound:
        """Cut other to self `-` operator"""
        difference = Shape.__sub__(self, other)
        if not isinstance(difference, Compound):
            difference = Shape.make_composite([difference])
        self.copy_attributes_to(difference, ["wrapped", "_NodeMixin__children"])
        return difference

    def center(self, center_of: CenterOf = CenterOf.MASS) -> Vector:
        """Return center of object

        Raises:
            ValueError: Center of GEOMETRY is not supported for this object
        """
        self._needs_geometry("center")
        if center_of == CenterOf.GEOMETRY:
            raise ValueError("Center of GEOMETRY is not supported for this object")
        if center_of == CenterOf.MASS:
            kind = unwrapped_shapetype(self)
            if kind == "vertex":
                raise NotImplementedError
            if kind == "compound":
                # OCCT's volume properties of a mixed compound: its solids only
                solids = [Solid(n) for n in _leaves(self.wrapped) if n.kind == "solid"]
                if not solids:
                    return Vector()
                return Shape.center(Compound(solids), center_of)
            return Shape.center(self, center_of)
        return self.bounding_box().center()

    def compound(self) -> Compound:
        """Return the Compound"""
        shape_list = self.compounds()
        entity_count = len(shape_list)
        if entity_count != 1:
            raise ValueError(f"Expected exactly one compound, found {entity_count}")
        return shape_list[0]

    def compounds(self) -> ShapeList[Compound]:
        """compounds - all the compounds in this Shape, however deeply nested,
        each after the compounds it holds and this one last"""
        if self.is_empty:
            return ShapeList()
        sub_compounds: list[Compound] = []
        if not isinstance(self.wrapped, CompoundNode):
            return ShapeList()
        for member in self:
            if isinstance(member.wrapped, CompoundNode):
                sub_compounds.extend(member.compounds())
        sub_compounds.append(self)
        return ShapeList(sub_compounds)

    def do_children_intersect(
        self, include_parent: bool = False, tolerance: float = 1e-5
    ) -> tuple[bool, tuple[Shape | None, Shape | None], float]:
        """Do any of the parts of this assembly intersect (compared at their global locations)?

        Returns:
            tuple[bool, tuple[Shape, Shape], float]:
                do the object intersect, intersecting objects, volume of intersection
        """
        children: list[Shape] = self._parts()
        placed: list[Shape] = [
            Shape.cast(_topods.located(part.wrapped, part.global_location.wrapped.Transformation()))
            for part in children
        ]
        if include_parent:
            children.insert(0, self)
            placed.insert(0, Compound(placed) if placed else self)
        boxes = [child.bounding_box() for child in placed]
        for i, j in combinations(range(len(children)), 2):
            a, b = boxes[i], boxes[j]
            if (a.min.X > b.max.X or b.min.X > a.max.X or a.min.Y > b.max.Y or b.min.Y > a.max.Y
                    or a.min.Z > b.max.Z or b.min.Z > a.max.Z):
                continue
            obj_intersection = placed[i].intersect(placed[j])
            if obj_intersection:
                common_volume = sum(s.volume for s in obj_intersection.solids())
                if common_volume > tolerance:
                    return (True, (children[i], children[j]), common_volume)
        return (False, (None, None), 0.0)

    def get_type(self, obj_type) -> list:
        """Extract the objects of the given type from a Compound (its members and those of the compounds it
        holds, not sub-shapes of other members)"""
        kind = {Vertex: "vertex", Edge: "edge", Face: "face", Shell: "shell", Solid: "solid", Wire: "wire",
                Compound: "compound"}[obj_type]
        results = []
        for comp in self.compounds():
            for child in comp.wrapped.children if isinstance(comp.wrapped, CompoundNode) else ():
                if child.kind == kind:
                    results.append(obj_type(child))
        return results

    def _global_elements(self) -> list[Shape]:
        """The immediate elements of this Compound, placed in global coordinates"""
        if not self.children:
            return list(self)
        base = self.global_location
        outside: dict[int, object] = {}
        for node in self.path:
            outside[id(node)] = None
            for joint in node.joints.values():
                if joint.parent is node:
                    outside[id(joint)] = joint
        elements: list[Shape] = []
        for child in self.children:
            placed = copy.deepcopy(child, dict(outside))
            placed.wrapped = _topods.moved(child.wrapped, base.wrapped.Transformation())
            elements.append(placed)
        return elements

    def _parts(self) -> list[Shape]:
        """The parts of this assembly, the nodes with their own geometry (pre-order)"""
        return [
            node
            for node in PreOrderIter(self)
            if node is not self and not (isinstance(node, Compound) and node.children)
        ]

    def _intersect(self, other, tolerance: float = 1e-6, include_touched: bool = False):
        """Single-object intersection for Compound (OR semantics over its elements)"""
        other = Shape.as_shape(other)
        self_elements = self._global_elements()
        if not self_elements:
            return None
        results: ShapeList = ShapeList()
        if isinstance(other, Compound):
            other_elements = other._global_elements()
        else:
            other_elements = [other]
        for self_elem in self_elements:
            for other_elem in other_elements:
                intersection = self_elem._intersect(other_elem, tolerance, include_touched)
                if intersection:
                    results.extend(intersection)
        unique = ShapeList(dict.fromkeys(results))
        return unique if unique else None

    def touch(self, other: Shape, tolerance: float = 1e-6) -> ShapeList:
        """Distribute touch over compound elements, placed in global coordinates"""
        results: ShapeList = ShapeList()
        for elem in self._global_elements():
            results.extend(elem.touch(other, tolerance))
        return ShapeList(dict.fromkeys(results))

    def drawing_view(self, viewpoint, up=(0, 0, 1), look_at=None, focus=None):
        """The line drawing of this shape as seen from a viewpoint"""
        return Mixin1D.drawing_view(self, viewpoint, up, look_at, focus)

    @deprecated("project_to_viewport is deprecated; use drawing_view instead.")
    def project_to_viewport(self, viewport_origin, viewport_up=(0, 0, 1), look_at=None, focus=None):
        """project_to_viewport (deprecated: use drawing_view)"""
        return self.drawing_view(viewport_origin, viewport_up, look_at, focus)

    def unwrap(self, fully: bool = True) -> Self | Shape:
        """Strip unnecessary Compound wrappers"""
        if len(self) == 1:
            single_element = next(iter(self))
            self.copy_attributes_to(single_element, ["wrapped", "_NodeMixin__children"])
            if isinstance(single_element, Compound):
                unwrapped = single_element.unwrap(fully)
                if not fully:
                    wrapper = next(
                        (cls for cls in (Part, Sketch, Curve) if isinstance(self, cls)),
                        Compound,
                    )
                    unwrapped = wrapper(unwrapped.wrapped)
                self.copy_attributes_to(unwrapped, ["wrapped", "_NodeMixin__children"])
                return unwrapped
            return single_element if fully else self
        return self

    def _rebuild_from_children(self) -> None:
        """Rebuild the node from the children at this Compound's location"""
        # pylint: disable=attribute-defined-outside-init
        loc = getattr(self._wrapped, "loc", None)
        kids = []
        for c in self.children:
            kids.append(_topods.moved(c.wrapped, loc) if loc is not None else c.wrapped)
        node = CompoundNode(kids)
        node.loc = loc
        self._wrapped = node

    def _relocated_node(self, trsf, absolute: bool) -> Node:
        """An assembly's node at a new Location, rebuilt from its children (who keep theirs)"""
        if not self.children:
            return super()._relocated_node(trsf, absolute)
        old = _topods.loc_of(self.wrapped)
        new_loc = trsf if absolute else trsf.Multiplied(old)
        kids = [_topods.moved(c.wrapped, new_loc) for c in self.children]
        node = CompoundNode(kids)
        node.loc = None if kb_.is_identity(new_loc) else new_loc
        node.tsh = _topods.tshape(self.wrapped)
        return node

    def _post_attach(self, parent: Compound):
        logger.debug("Updated parent of %s to %s", self.label, parent.label)
        parent._rebuild_from_children()

    def _post_attach_children(self, children: Iterable[Shape]):
        if children:
            self._rebuild_from_children()

    def _post_detach(self, parent: Compound):
        if parent.children:
            parent._rebuild_from_children()

    def _post_detach_children(self, children):
        if children:
            self._rebuild_from_children()

    def _pre_attach(self, parent: Compound):
        if not isinstance(parent, Compound):
            raise ValueError("`parent` must be of type Compound")

    def _pre_attach_children(self, children):
        if not all(isinstance(child, Shape) for child in children):
            raise ValueError("Each child must be of type Shape")

    def _remove(self, shape: Shape) -> Compound:
        """Return self with the specified shape removed"""
        if not self.is_empty:
            kids = [c for c in self.wrapped.children if not _topods.is_same(c, shape.wrapped)]
            node = CompoundNode(kids)
            node.loc = getattr(self.wrapped, "loc", None)
            self._wrapped = node
        return self


class Curve(Compound):
    """A Compound containing 1D objects - aka Edges"""

    build123d_type: ClassVar[str] = "Curve"
    __add__ = Mixin1D.__add__  # type: ignore

    @property
    def _dim(self) -> int:
        return 1

    def __matmul__(self, position: float) -> Vector:
        """Position on curve operator @ - only works if continuous"""
        return Wire(self.edges()).position_at(position)

    def __mod__(self, position: float) -> Vector:
        """Tangent on wire operator % - only works if continuous"""
        return Wire(self.edges()).tangent_at(position)

    def __xor__(self, position: float) -> Location:
        """Location on wire caret operator ^ - only works if continuous"""
        return Wire(self.edges()).location_at(position)

    @property
    def length(self) -> float:
        return sum(e.length for e in self.edges())

    def wire(self) -> Wire:
        """Return the Wire created from the edges"""
        wires = self.wires()
        if len(wires) != 1:
            raise ValueError(f"Expected exactly one wire, found {len(wires)}")
        return wires[0]

    def wires(self, select: Select = Select.ALL) -> ShapeList[Wire]:  # type: ignore
        """A list of wires created from the edges"""
        return Wire.combine(self.edges(select))


class Sketch(Compound):
    """A Compound containing 2D objects - aka Faces"""

    build123d_type: ClassVar[str] = "Sketch"

    @property
    def _dim(self) -> int:
        return 2

    def __iadd__(self, other) -> Sketch:
        return self + other


class Part(Compound):
    """A Compound containing 3D objects - aka Solids"""

    build123d_type: ClassVar[str] = "Part"

    @property
    def _dim(self) -> int:
        return 3

    def __iadd__(self, other) -> Part:
        return self + other


_CLS["Compound"] = Compound
_CLS["Curve"] = Curve
_CLS["Sketch"] = Sketch
_CLS["Part"] = Part

Shape.register_composite_factory(None, Compound)
Shape.register_composite_factory(1, Curve)
Shape.register_composite_factory(2, Sketch)
Shape.register_composite_factory(3, Part)

# Each topology module registers its own classes upstream; the faber backend's lower modules predate the
# registry, so they are registered here, once all are imported.
for _kind, _name in (("vertex", "Vertex"), ("edge", "Edge"), ("wire", "Wire"), ("face", "Face"),
                     ("shell", "Shell"), ("solid", "Solid")):
    Shape.shape_constructors.setdefault(_kind, _CLS[_name])
Shape.register_shape_constructor("compound", Compound)
Shape.register_shape_constructor("compsolid", Compound)


def _axis_edge(axis: Axis) -> Edge:
    """The axis as its line edge (Edge(axis), as upstream); a failure is raised, never replaced"""
    return Edge(axis)


def _plane_face(plane: Plane) -> Face:
    """The plane as its face (Face(plane), as upstream); a failure is raised, never replaced"""
    return Face(plane)


Shape.geometry_constructors.setdefault(Vector, Vertex)
Shape.geometry_constructors.setdefault(Location, lambda loc: Vertex(loc.position))
Shape.geometry_constructors.setdefault(Axis, _axis_edge)
Shape.geometry_constructors.setdefault(Plane, _plane_face)


def __getattr__(name: str):
    """Upstream helpers the faber backend has not ported: importable, refused when used"""
    if name.startswith("__"):
        raise AttributeError(name)
    from . import _bridge

    return _bridge.missing(f"{__name__}.{name}")
